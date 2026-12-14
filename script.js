/* ==========================================================================
   ASL Live Caption Studio v8.2 — Mobile & iOS Safari Engine
   - MediaPipe Holistic (Face, Upper-Body Pose, & Dual Hands)
   - 24-Frame x 64-Float Temporal Motion Sequences (DTW + TF.js 1D-CNN + ONNX)
   - Release-Locked Finite State Machine (IDLE -> DETECTING -> COMMITTED -> WAIT_FOR_RELEASE)
   - Parallel 1-Hand & 2-Hand Auto Mode + Non-Manual Cues
   - Blind Practice Test & Confusion Matrix + Full-Screen Conversation Mode
   ========================================================================== */

(() => {
  "use strict";

  const SEQ_LEN = 24;
  const FEAT_DIM = 64;
  const DB_NAME = "ASLCaptionStudioV4";
  const DB_STORE = "motionSigns";

  const LABEL_REGEX = /^[A-Z0-9][A-Z0-9 '_-]{0,39}$/;
  const HAND_DROP_GRACE_MS = 150, NEUTRAL_RELEASE_MS = 250;
  // Share one queue across live, clip and validation runs, even after a rejection.
  let inference = Promise.resolve();
  function exclusive(task) {
    const result = inference.then(task);
    inference = result.catch(() => {});
    return result;
  }

  // One in flight, one replaceable pending request. A superseded frame cannot commit.
  function latestQueue(run){
    let running=false,pending;
    async function drain(job){
      running=true;
      try { job.resolve(await run(job.payload)); }
      catch(error){job.reject(error);}
      finally {
        running=false;
        if(pending){const next=pending;pending=null;drain(next);}
      }
    }
    return payload=>new Promise((resolve,reject)=>{
      const job={payload,resolve,reject};
      if(!running)return void drain(job);
      pending?.reject(Error('Superseded frame'));
      pending=job;
    });
  }

  function inferenceWorker(){
    let model,library={};
    self.onmessage=async ({data:job})=>{
      try {
        if(job.kind==='dtw'){
          if(job.library)library=job.library;
          self.postMessage({result:scoreTemplates(job.flat,library,computeSequenceDTW)});
          return;
        }
        if(job.kind==='load'){
          const base='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';
          importScripts(base+'ort.min.js');
          ort.env.wasm.wasmPaths=base;
          ort.env.wasm.numThreads=1;
          model=await ort.InferenceSession.create(job.buf,{executionProviders:['wasm']});
          self.postMessage({result:{inputNames:model.inputNames,outputNames:model.outputNames}});
          return;
        }
        const tensor=new ort.Tensor('float32',job.data,job.dims);
        const outputs=await model.run({[model.inputNames[0]]:tensor});
        const out=outputs[model.outputNames[0]];
        self.postMessage({result:{dims:out.dims,data:out.data}});
      } catch(error){self.postMessage({error:String(error)});}
    };
  }

  function workerChannel(){
    const code='const SEQ_LEN=24,FEAT_DIM=64;let prior=new Float32Array(25),current=new Float32Array(25);'+
      computeSequenceDTW.toString()+scoreTemplates.toString()+'('+inferenceWorker.toString()+')();';
    const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
    let worker,closed=false,fail;
    try { worker=new Worker(url); } finally { URL.revokeObjectURL(url); }
    function close(){
      closed=true;
      worker.terminate();
      fail?.(Error('Worker closed'));
    }
    const send=latestQueue(job=>new Promise((resolve,reject)=>{
      if(closed)return reject(Error('Worker unavailable'));
      const timer=setTimeout(close,job.kind==='load'?30000:10000);
      function end(){clearTimeout(timer);fail=null;}
      fail=error=>{end();reject(error);};
      worker.onerror=e=>{fail?.(Error(e.message));close();};
      worker.onmessage=({data})=>{end();data.error?reject(Error(data.error)):resolve(data.result);};
      try { worker.postMessage(job); } catch(error){end();reject(error);}
    }));
    return {send,close};
  }

  async function openModel(buf){
    if(typeof Worker==='undefined')return ort.InferenceSession.create(buf,{executionProviders:['wasm']});
    const channel=workerChannel();
    try {
      const names=await channel.send({kind:'load',buf});
      return {...names,worker:true,release:channel.close,async run(inputs){
        const {data,dims}=inputs[names.inputNames[0]];
        const output=await channel.send({kind:'run',data,dims});
        return {[names.outputNames[0]]:output};
      }};
    } catch(error){channel.close();throw error;}
  }

  let dtwChannel,libraryRevision=0,sentRevision=-1;
  function scoreTemplates(flat,library,distance){
    return Object.entries(library).map(([label,{takes}])=>{
      let best=Infinity;
      for(const take of takes)best=Math.min(best,distance(flat,take));
      return {label,score:Math.min(.99,Math.exp(-1.65*best)),type:'SIGN',source:'Custom DTW Motion'};
    });
  }

  async function templateMatches(flat,library){
    if(!Object.keys(library).length)return [];
    if(typeof Worker==='undefined')return scoreTemplates(flat,library,computeSequenceDTW);
    dtwChannel??=workerChannel();
    const revision=libraryRevision;
    const channel=dtwChannel;
    try {
      const result=await channel.send({kind:'dtw',flat,library:revision===sentRevision?null:library});
      sentRevision=revision;
      return result;
    } catch(error){
      if(error.message!=='Superseded frame' && channel===dtwChannel){
        channel.close();
        dtwChannel=null;
        sentRevision=-1;
      }
      throw error;
    }
  }

  // Right-aligned 20 Hz grid. Optional edge padding is for classifier warm-up only.
  function resampleSequence(frames,count=24,width=64,field='feat',warmup=false){
    if(!frames.length)return null;
    const start=frames.at(-1).ms-(count-1)*50;
    const out=new Float32Array(count*width);
    let hi=frames.length-1;
    for(let i=count-1;i>=0;i--){
      const target=start+i*50;
      while(hi>0 && frames[hi-1].ms>=target){
        const dt=frames[hi].ms-frames[hi-1].ms;
        if(dt<0||dt>150)return null;
        hi--;
      }
      const b=frames[hi],a=b.ms===target?b:frames[hi-1];
      if(!a){
        if(!warmup)return null;
        for(let j=0;j<=i;j++)out.set(b[field],j*width);
        return out;
      }
      if(b.ms-a.ms>150 || a.ms>target || a[field]?.length!==width || b[field]?.length!==width)return null;
      const fraction=a===b?0:(target-a.ms)/(b.ms-a.ms);
      const offset=i*width;
      for(let k=0;k<width;k++)out[offset+k]=a[field][k]*(1-fraction)+b[field][k]*fraction;
      // Do not interpolate a wrist toward zero across an unresolved observation gap.
      if(width===161 && a!==b){
        for(let side=0;side<2;side++){
          const mask=153+side;
          const present=a.f[mask]>0 && b.f[mask]>0;
          out[offset+mask]=present ? .5 : 0;
          if(!present)out.fill(0,offset+27+side*63,offset+90+side*63);
        }
      }
    }
    return out;
  }

  function keepWindow(buffer,ms,count){
    const cutoff=ms-(count-1)*50;
    while(buffer.length>1 && buffer[1].ms<=cutoff)buffer.shift();
  }

  function activePose(input,frames){
    if(!input.domHand)return false;
    const f=input.feat;
    let energy=0;
    const h=input.domHand,scale=Math.max(.04,dist3(h[0],h[9]));
    for(const [tip,mcp] of [[4,2],[8,5],[12,9],[16,13],[20,17]])
      energy+=(dist3(h[tip],h[mcp])/scale)**2;
    const previous=frames.at(-2);
    const speed=previous?Math.hypot(f[48]-previous.feat[48],f[49]-previous.feat[49])*
      1000/Math.max(1,frames.at(-1).ms-previous.ms):0;
    return energy>.12 && (f[49]<.85 || speed>.45);
  }

  function distribution(scores,temperature=1){
    const logits=scores.map(v=>Math.log(Math.max(1e-9,v))/temperature);
    const max=Math.max(...logits);
    const values=logits.map(x=>Math.exp(x-max));
    const sum=values.reduce((a,b)=>a+b,0);
    return values.map(x=>x/sum);
  }

  function uncertain(scores,threshold=.75){
    const sorted=[...scores].sort((a,b)=>b-a);
    const entropy=sorted.length>1?-sorted.reduce((h,p)=>h+p*Math.log(Math.max(p,1e-9)),0)/Math.log(sorted.length):0;
    return !sorted.length || !sorted.every(Number.isFinite) || sorted[0]<threshold ||
      sorted[0]-(sorted[1]??0)<.15 || entropy>.55;
  }

  const isCTC=width=>width===63 || width===129;

  // The canonical XYZ stream has already been resampled onto the 50 ms grid.
  function handFeatures129(xyz){
    if(!xyz.length || xyz.length%63)throw Error('Expected 21 XYZ points per step');
    const result=new Float32Array(xyz.length/63*129);
    for(let i=0,j=0;i<xyz.length;i+=63,j+=129){
      for(let k=0;k<63;k++){
        result[j+k]=xyz[i+k];
        if(i)result[j+63+k]=xyz[i+k]-xyz[i-63+k];
      }
      const [ax,ay,az]=xyz.subarray(i+15,i+18);
      const [bx,by,bz]=xyz.subarray(i+51,i+54);
      const normal=[ay*bz-az*by,az*bx-ax*bz,ax*by-ay*bx];
      const norm=Math.hypot(...normal);
      if(norm>1e-8)result.set(normal.map(x=>x/norm),j+126);
    }
    return result;
  }

  function lexiconTrie(words){
    const root=new Map();
    for(const word of words){
      let node=root;
      for(const ch of word.toUpperCase()){
        if(!node.has(ch))node.set(ch,new Map());
        node=node.get(ch);
      }
    }
    return root;
  }

  function prefixBonus(text,trie){
    if(!trie)return 0;
    const word=text.slice(text.lastIndexOf(' ')+1).toUpperCase();
    if(!word)return 0;
    let node=trie;
    for(const ch of word){
      node=node.get(ch);
      if(!node)return 0;
    }
    return .3;
  }

  // Recover the most likely time span of each symbol for the selected beam.
  // Blank states between identical symbols are mandatory.
  function alignSymbols(rows,vocab,text){
    const ids=[0];
    for(const ch of text)ids.push(vocab.indexOf(ch),0);
    const path=[];
    let cost=ids.map((_,i)=>i===0?0:-Infinity);
    for(const row of rows){
      const prev=[];
      cost=ids.map((id,i)=>{
        let k=i;
        if(i && cost[i-1]>cost[k])k=i-1;
        if(i>=2 && id && id!==ids[i-2] && cost[i-2]>cost[k])k=i-2;
        prev.push(k);
        return cost[k]+row[id];
      });
      path.push(prev);
    }
    let k=cost.at(-1)>cost.at(-2)?ids.length-1:ids.length-2;
    const spans=Array.from(text,ch=>({ch,lo:Infinity,hi:0}));
    for(let i=rows.length-1;i>=0;i--){
      if(k%2){
        const span=spans[(k-1)/2];
        span.lo=i/rows.length;
        span.hi=Math.max(span.hi,(i+1)/rows.length);
      }
      k=path[i][k];
    }
    return spans;
  }

  // Local Agreement-2 on the overlapping part of successive windows.
  // A symbol's absolute interval distinguishes a hold from a second occurrence.
  function agreeLetters(stream,spans,end,duration){
    if(end===stream.end)return '';
    const start=end-duration;
    if(end<stream.end || start>=stream.end)stream.until=-Infinity;
    const current=spans.map(({ch,lo,hi})=>({ch,start:start+lo*duration,end:start+hi*duration}));
    const prior=(stream.previous||[]).filter(p=>p.end>start);
    let added='';
    if(end>stream.end && start<stream.end){
      let i=0;
      for(const token of current){
        if(token.start>=stream.end)break;
        while(i<prior.length && prior[i].end<=token.start && prior[i].end<=stream.until)i++;
        const old=prior[i++];
        if(!old || old.ch!==token.ch || token.start>=old.end || token.end<=old.start)break;
        if(token.start>=(stream.until??-Infinity))added+=token.ch;
        stream.until=Math.max(stream.until??-Infinity,token.end);
      }
    }
    stream.previous=current;
    stream.end=end;
    return added;
  }

  function relativeBeamMass(beams){
    const maxLp=Math.max(...beams.map(b=>b.logProb));
    return distribution(beams.map(b=>Math.exp(b.logProb-maxLp)));
  }

  function decodeCTC(output,vocab,trie=null){
    const [batch,time,width]=output.dims;
    if(output.dims.length!==3||batch!==1||width!==vocab.length||time<1||
       output.data.length!==time*width)throw Error('Invalid CTC output');
    const rows=[];
    for(let t=0;t<time;t++){
      const row=Array.from(output.data.slice(t*width,(t+1)*width));
      const max=Math.max(...row);
      const norm=max+Math.log(row.reduce((sum,x)=>sum+Math.exp(x-max),0));
      rows.push(row.map(x=>x-norm));
    }
    const beams=ctcPrefixBeamDecode(rows,vocab,{trie});
    const best=beams[0];
    if(!best?.text.trim())return null;
    const relative=relativeBeamMass(beams);
    const score=Math.exp(best.logProb/time);
    if(uncertain(relative)||score<.75)return null;
    const result={label:best.text,type:'LETTER',source:'CTC spelling',confidence:score,
      margin:relative[0]-(relative[1]??0),uncertainFlags:['NAME'],
      top3:beams.slice(0,3).map((b,i)=>({label:b.text||'blank',score:relative[i],source:'CTC'}))};
    Object.defineProperty(result,'spans',{value:alignSymbols(rows,vocab,best.text)});
    return result;
  }

  // Application State
  const state = {
    camRunning: false,
    facingMode: "user", // "user" (front) | "environment" (rear)
    stream: null,
    holistic: null,
    rafId: null,
    isProcessingFrame: false, generation: 0, dominantHand: 'AUTO',
    neutralSince:null, missingSince:null, observedAt:null, wasDual:false, dropout:false,
    onnxExpectedClasses:0,
    liteMode: window.innerWidth < 900,
    recognitionMode: "AUTO", // "AUTO" | "LETTERS" | "NUMBERS"
    confGate: 0.85,
    dwellMs: 750,

    // Finite State Machine (prevents repeated firing of held signs)
    fsmState: "IDLE", // "IDLE" | "DETECTING" | "COMMITTED" | "WAIT_FOR_RELEASE"
    candidateLabel: null,
    candidateStartTime: 0,
    lockedLabel: null,
    lastHandSeenTime: 0,
    autoSpaceInserted: true,
    autoPeriodInserted: true,

    // Rolling 24-frame Holistic buffer
    frameBuffer: [],
    indexTrail: [], pinkyTrail: [], v6Buffer: [], onnxShape:[1,24,64],

    // Non-Manual Markers
    nmm: {
      browRaise: false,
      browFurrow: false,
      headShake: false,
      headNod: false,
      noseXHistory: [],
      noseYHistory: []
    },

    // Transcript & Undo History
    glossTokens: [],
    undoStack: [],
    reviewQueue: [],
    customDictionary: new Set(["ASL", "GITHUB", "SAFARI", "IPHONE", "RIT"]),
    lastCommittedType: null, // "LETTER" | "NUMBER" | "SIGN"

    // Custom Multi-Take Library & Models
    customSigns: {}, // { LABEL: { label, takes: [Float32Array(24*64)...], updatedAt } }
    isRecordingTake: false,
    recordLabel: "",
    recordedFrames: [],
    tfModel: null,
    tfLabels: [],
    onnxSession: null,
    onnxLabels: [],

    // Practice Test & Confusion Matrix
    practiceActive: false,
    practiceTarget: null,
    practiceStats: {
      passed: 0,
      total: 0,
      matrix: {} // { "TARGET -> PREDICTED": count }
    }
  };

  // Embedded English Dictionary for Fingerspelling Auto-Fix
  const BASE_DICTIONARY = [
    "HELLO", "THANK", "THANKS", "YOU", "PLEASE", "SORRY", "HELP", "WORK", "MORE",
    "YES", "NO", "GOOD", "MORNING", "AFTERNOON", "NIGHT", "FRIEND", "MEET",
    "DIFFERENT", "WITH", "DONE", "FINISHED", "WATER", "FOOD", "EAT", "DRINK",
    "COFFEE", "TEA", "HOME", "SCHOOL", "CLASS", "TEACHER", "STUDENT", "INTERPRETER",
    "DOCTOR", "HOSPITAL", "EMERGENCY", "NAME", "WHAT", "WHERE", "WHEN", "WHY",
    "WHO", "HOW", "TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER", "TIME",
    "LOVE", "FAMILY", "MOTHER", "FATHER", "SISTER", "BROTHER", "UNDERSTAND",
    "REPEAT", "SLOW", "AGAIN", "WAIT", "STOP", "GO", "COME", "WANT", "NEED",
    "LIKE", "HAVE", "KNOW", "THINK", "LEARN", "SIGN", "LANGUAGE", "ENGLISH"
  ];

  const LETTERS='ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  const groups={
    'Everyday':"HELLO HI GOODBYE BYE PLEASE THANK-YOU WELCOME SORRY EXCUSE-ME YES NO OK GOOD BAD FINE GREAT NICE WONDERFUL AMAZING AWESOME BEST BETTER WORSE SAME DIFFERENT RIGHT WRONG TRUE FALSE READY REALLY MAYBE SURE OF-COURSE EASY HARD NEW OLD BIG SMALL LONG SHORT FAST SLOW HOT COLD CLEAN DIRTY OPEN CLOSE START FINISH DONE MORE LESS ENOUGH ALL NONE TOGETHER ALONE AGAIN NEXT FIRST LAST IMPORTANT BEAUTIFUL FAVORITE FREE BUSY FUN FUNNY LUCKY CAREFUL SAFE DANGER",
    'Questions':"WHO WHAT WHEN WHERE WHY HOW WHICH WHOSE HOW-MANY HOW-MUCH HOW-LONG HOW-OFTEN WHAT-TIME WHAT-FOR HOW-OLD HAPPEN MEAN EXPLAIN SHOW TELL ASK ANSWER QUESTION EXAMPLE UNDERSTAND DON'T-UNDERSTAND KNOW DON'T-KNOW CONFUSED CLEAR REPEAT SLOW-DOWN SPELL NAME TRUE REALLY CAN CAN'T WILL WON'T HAVE DON'T-HAVE WANT DON'T-WANT NEED SHOULD MUST NOT NEVER IF BECAUSE BUT AND OR WITH WITHOUT FOR ABOUT FROM TO IN ON AT BEFORE AFTER DURING UNTIL SINCE HERE THERE THIS THAT THESE THOSE",
    'Deaf life':"DEAF HEARING HARD-OF-HEARING ASL SIGN SIGN-LANGUAGE FINGERSPELL ALPHABET GLOSS LANGUAGE ENGLISH NEPALI INTERPRETER INTERPRET CAPTION CAPTIONS TRANSCRIPT ACCESS ACCESSIBLE ACCESSIBILITY ACCOMMODATION COMMUNITY CULTURE IDENTITY HISTORY STORY POETRY THEATRE ART VISUAL COMMUNICATION COMMUNICATE TEXT TYPE WRITE READ CHAT MESSAGE VIDEO VIDEO-CALL VIDEOPHONE RELAY ZOOM CAMERA LIGHT DARK FACE EYES EYEBROWS MOUTH EXPRESSION HANDS BODY LOOK WATCH SEE ATTENTION WAVE TOUCH TURN WAIT PAUSE STOP START FAST SLOW CLEAR UNDERSTAND LEARN TEACH PRACTICE HELP SUPPORT RESPECT",
    'People':"I ME MY MINE MYSELF YOU YOUR YOURSELF HE SHE THEY THEM THEIR HIS HER WE US OUR EVERYONE SOMEONE NOBODY PERSON PEOPLE MAN WOMAN CHILD CHILDREN BABY BOY GIRL ADULT FAMILY MOM MOTHER DAD FATHER PARENTS BROTHER SISTER SON DAUGHTER GRANDMA GRANDPA AUNT UNCLE COUSIN NIECE NEPHEW HUSBAND WIFE MARRIED SINGLE DIVORCED FRIEND BEST-FRIEND GIRLFRIEND BOYFRIEND PARTNER ROOMMATE NEIGHBOR TEAM TEACHER STUDENT BOSS MANAGER DOCTOR NURSE INTERPRETER CUSTOMER GUEST",
    'Feelings':"HAPPY SAD ANGRY EXCITED TIRED SLEEPY SICK FINE OK WORRIED NERVOUS SCARED AFRAID SHY PROUD SURPRISED EMBARRASSED FRUSTRATED UPSET BORED LONELY STRESSED CALM RELIEVED INTERESTED CURIOUS CONFUSED COMFORTABLE UNCOMFORTABLE HUNGRY THIRSTY FEEL LOVE I-LOVE-YOU LIKE DON'T-LIKE HATE MISS HOPE WISH DREAM TRUST BELIEVE CARE ENJOY SMILE LAUGH CRY THINK REMEMBER FORGET UNDERSTAND AGREE DISAGREE",
    'Actions':"GO COME ARRIVE LEAVE STAY LIVE MOVE WALK RUN DRIVE RIDE FLY TRAVEL VISIT MEET SIT STAND SLEEP WAKE-UP REST EAT DRINK COOK WASH CLEAN SHOWER SHOP BUY SELL PAY GIVE TAKE BRING SEND GET RECEIVE FIND LOSE KEEP PUT PICK-UP DROP MAKE BUILD CREATE FIX CHANGE CHOOSE TRY WORK PLAY SWIM DANCE DRAW PAINT READ WRITE STUDY LEARN TEACH SHARE HELP SHOW EXPLAIN LISTEN WATCH LOOK SEE HEAR TALK CALL TEXT TELL ASK ANSWER PLAN CANCEL CHECK FINISH WAIT SEARCH USE OPEN CLOSE TURN WIN LOSE START CONTINUE DECIDE SAVE DOWNLOAD UPLOAD PRINT SEND COPY PASTE DELETE",
    'Time':"NOW TODAY YESTERDAY TOMORROW TONIGHT MORNING AFTERNOON EVENING NIGHT NOON MIDNIGHT EARLY LATE SOON LATER RECENTLY PAST PRESENT FUTURE ALREADY STILL YET ALWAYS OFTEN SOMETIMES NEVER EVERY-DAY AGAIN ONCE TWICE SECOND MINUTE HOUR DAY WEEK WEEKEND MONTH YEAR TIME DATE CALENDAR SCHEDULE APPOINTMENT BIRTHDAY HOLIDAY VACATION BREAK SPRING SUMMER FALL WINTER MONDAY TUESDAY WEDNESDAY THURSDAY FRIDAY SATURDAY SUNDAY JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER DECEMBER",
    'School':"SCHOOL COLLEGE UNIVERSITY RIT NTID CAMPUS CLASS CLASSROOM COURSE LECTURE PROFESSOR TEACHER STUDENT ADVISOR TUTOR MAJOR MINOR DEGREE GRADUATE GRADUATION SEMESTER REGISTER WAITLIST HOMEWORK ASSIGNMENT PROJECT GROUP PRESENTATION QUIZ TEST EXAM FINAL STUDY PRACTICE REVIEW GRADE PASS FAIL LATE DEADLINE DUE BOOK PAPER PEN PENCIL NOTES COMPUTER LAPTOP INTERNET LIBRARY LAB OFFICE DINING DORM APARTMENT HOUSING ROOM RENT CLUB EVENT MEETING MATH SCIENCE BUSINESS FINANCE ACCOUNTING ECONOMICS STATISTICS MANAGEMENT MIS DATA ANALYSIS PROGRAMMING EXCEL SQL PYTHON",
    'Work':"WORK JOB CAREER INTERNSHIP CO-OP APPLY APPLICATION RESUME INTERVIEW OFFER HIRE SALARY PAY MONEY DOLLAR PRICE COST CHEAP EXPENSIVE FREE BUDGET BANK CARD CASH CREDIT DEBIT TAX BILL SAVE SPEND BALANCE ACCOUNT BUSINESS COMPANY OFFICE TEAM PROJECT TASK PLAN MEETING REPORT EMAIL MESSAGE PHONE WEBSITE PASSWORD LINK FILE FOLDER DOCUMENT SPREADSHEET CHART GRAPH DATA DATABASE SYSTEM SOFTWARE TECHNOLOGY AI MODEL TRAIN ERROR PROBLEM SOLUTION IDEA GOAL EXPERIENCE SKILL AVAILABLE",
    'Food':"FOOD BREAKFAST LUNCH DINNER SNACK EAT DRINK WATER COFFEE TEA MILK JUICE SODA BREAD BUTTER EGG CHEESE RICE NOODLES SOUP SALAD VEGETABLE FRUIT APPLE BANANA ORANGE GRAPE POTATO MEAT CHICKEN BEEF PORK FISH PIZZA SANDWICH BURGER FRIES CAKE COOKIE ICE-CREAM CHOCOLATE SUGAR SALT PEPPER SWEET SOUR SPICY DELICIOUS HUNGRY THIRSTY FULL ALLERGY MENU ORDER RESTAURANT STORE GROCERY KITCHEN REFRIGERATOR TABLE PLATE CUP FORK SPOON",
    'Places':"HOME HOUSE ROOM BATHROOM BEDROOM KITCHEN DOOR WINDOW CHAIR BED OUTSIDE INSIDE CITY TOWN COUNTRY CANADA AMERICA NEPAL TORONTO ROCHESTER NEW-YORK STORE MALL BANK PARK CHURCH MOSQUE TEMPLE HOSPITAL CLINIC PHARMACY GYM POOL SCHOOL LIBRARY AIRPORT HOTEL BUS TRAIN CAR TAXI BIKE PLANE ROAD STREET PARKING TICKET MAP ADDRESS LEFT RIGHT STRAIGHT NEAR FAR BACK FRONT UP DOWN NORTH SOUTH EAST WEST WEATHER SUN RAIN SNOW WIND CLOUD STORM UMBRELLA",
    'Health':"HELP EMERGENCY SAFE DANGER STOP WAIT PLEASE CALL POLICE FIRE AMBULANCE HOSPITAL DOCTOR NURSE MEDICINE ALLERGY PAIN HURT SICK FEVER COUGH HEADACHE DIZZY TIRED HEALTH BETTER WORSE BREATHE FALL ACCIDENT HEAD FACE EYE EAR NOSE MOUTH TEETH THROAT NECK SHOULDER ARM HAND FINGER CHEST HEART STOMACH BACK LEG FOOT KNEE BODY",
    'Campus life':"DORM ROOMMATE SUITE RESIDENCE HOUSING LEASE LANDLORD RENT DEPOSIT MAINTENANCE LAUNDRY CAFETERIA DINING GROCERY GROCERIES FREEZER MICROWAVE KITCHEN MOVE-IN MOVE-OUT SEMESTER SYLLABUS ENROLL REGISTRATION WAITLIST PREREQUISITE ELECTIVE CREDIT MAJOR MINOR ADVISOR TUTOR TUTORING LAB LECTURE MODULE PORTAL ASSIGNMENT DEADLINE QUIZ MIDTERM FINALS DIPLOMA DEGREE TRANSFER GRADUATION SCHOLARSHIP TUITION BURSARY FINANCIAL-AID TRANSCRIPT TEXTBOOK CALCULATOR WHITEBOARD PROJECTOR CAMPUS SHUTTLE PARKING PERMIT",
    'Access & advocacy':"ADVOCATE ADVOCACY BARRIER AUDISM INCLUSION EQUITY RIGHTS PRIVACY CONSENT CONFIDENTIAL REQUEST ARRANGE CONFIRM CANCEL RESCHEDULE AVAILABLE AVAILABILITY CAPTIONING SUBTITLE SUBTITLES TRANSCRIPTION CART VRS TTY VRI CDI INTERPRETING DEAFBLIND TACTILE PROTACTILE LOW-VISION SIGHTLINE VISIBILITY GLARE SHADOW BACKLIGHT FRAMING CONTRAST BRIGHTNESS FLASH ALERT VIBRATION NOTIFICATION PIN SPOTLIGHT SCREEN-SHARE MICROPHONE MUTE UNMUTE LAG RECONNECT BANDWIDTH WEBCAM CLARIFY REPHRASE REPEAT SPELL SLOW-DOWN",
    'Careers & finance':"CO-OP RECRUITER RESUME COVER-LETTER REFERENCE REFERRAL INTERNSHIP INTERN PORTFOLIO LINKEDIN INTERVIEW HIRE HIRING ONBOARDING SUPERVISOR MANAGER EMPLOYEE EMPLOYER CONTRACT PART-TIME FULL-TIME REMOTE HYBRID SALARY WAGE HOURLY OVERTIME PAYCHECK PAYROLL TAX BENEFITS INSURANCE ACCOUNTING FINANCE ANALYST ANALYSIS DATABASE SPREADSHEET EXCEL SQL DASHBOARD REPORT CHART GRAPH METRIC BUDGET EXPENSE INCOME PROFIT REVENUE BALANCE SAVINGS ACCOUNT TRANSACTION INVOICE RECEIPT REFUND DISCOUNT PURCHASE CASH CREDIT-CARD DEBIT LOAN INTEREST DEBT INVEST MARKET ECONOMY INFLATION CURRENCY",
    'Clubs & sports':"TREASURER PRESIDENT VICE-PRESIDENT SECRETARY BOARD COMMITTEE ELECTION NOMINATE VOTE AGENDA MINUTES MOTION APPROVE REJECT REIMBURSE FUNDRAISER SPONSOR DONATE CHARITY VOLUNTEER ORGANIZE EVENT VENUE RESERVE CATERING TICKET RSVP AUDIENCE STAGE PERFORMANCE FESTIVAL WORKSHOP CONFERENCE TOURNAMENT LEAGUE TEAMMATE COACH REFEREE SCORE WIN LOSE TIE CHAMPION MEDAL TROPHY BADMINTON VOLLEYBALL BASKETBALL FOOTBALL SOCCER BASEBALL TENNIS HOCKEY SWIM RUN JUMP SERVE PASS BLOCK COURT FIELD GYM FITNESS STRETCH TRAINING WEIGHT EXERCISE REST",
    'Getting around':"ROUTE MAP GPS STATION TERMINAL PLATFORM SUBWAY STREETCAR FERRY TAXI RIDESHARE BICYCLE HELMET WHEELCHAIR RAMP ELEVATOR ESCALATOR STAIRS ENTRANCE EXIT HALLWAY LOBBY BASEMENT UPSTAIRS DOWNSTAIRS INTERSECTION CROSSWALK SIDEWALK CORNER BRIDGE TUNNEL HIGHWAY TRAFFIC DETOUR DELAY RUSH-HOUR DEPARTURE ARRIVAL BOARDING GATE FLIGHT AIRLINE LUGGAGE SUITCASE BACKPACK PASSPORT CUSTOMS BORDER DESTINATION HOTEL CHECK-IN CHECK-OUT RESERVATION TRIP VACATION TRAVEL NORTH SOUTH EAST WEST STRAIGHT OPPOSITE ACROSS BETWEEN BESIDE BEHIND NEARBY",
    'Numbers & colors':"ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY THIRTY FORTY FIFTY SIXTY SEVENTY EIGHTY NINETY HUNDRED THOUSAND MILLION COLOR BLACK WHITE RED BLUE GREEN YELLOW ORANGE PURPLE PINK BROWN GRAY GOLD SILVER"
  };
  const bank=Object.fromEntries(Object.entries(groups).map(([name,list])=>[name,list.split(' ')]));
  const vocabulary=[...new Set([...Object.values(bank).flat(),...BASE_DICTIONARY,'THANK YOU','I LOVE YOU'])];
  BASE_DICTIONARY.push(...vocabulary.filter(w=>/^[A-Z]+$/.test(w)&&!BASE_DICTIONARY.includes(w)));
  const cueNames={browRaise:'Brows raised',browFurrow:'Brows lowered',headShake:'Head shake',
    headNod:'Head nod',mouthOpen:'Mouth open',lipRound:'Lips rounded',eyeWide:'Eyes wide',
    squint:'Eyes narrowed',puffed:'Cheeks puffed',gaze:'Gaze shift',mm:'Mouth MM',cha:'Mouth CHA',th:'Mouth TH'};
  const cuesOf=n=>Object.keys(cueNames).filter(key=>n[key]);
  const mergeCues=(...lists)=>[...new Set(lists.flat())];
  const manualCues=new Set();
  function currentCues(){return mergeCues(cuesOf(state.nmm),[...manualCues]);}

  // Original practice prompts. Each step identifies the span of a visual cue.
  const lessons=[
    ['Yes / no','Are you ready?',[['YOU READY','browRaise']],72],
    ['WH question','Where is the meeting?',[['MEETING',''],['WHERE','browFurrow']],73],
    ['Topic and comment','As for that book, I like it.',[['THAT BOOK','browRaise'],['I LIKE','']],39],
    ['Negation','I don’t want coffee.',[['COFFEE',''],['I NOT WANT','headShake']],null],
    ['Two cues','As for tomorrow, what time?',[['TOMORROW','browRaise'],['TIME WHAT','browFurrow']],26]
  ];
  function lessonTokens(steps){
    return steps.flatMap(([phrase,cue])=>phrase.split(' ').map(text=>({text,isSpelled:false,cues:cue?[cue]:[]})));
  }
  function practiceSteps(word){
    const clean=word.trim().toUpperCase();
    return /^[A-Z]+(?:[ '-]+[A-Z]+)*$/.test(clean)?[...clean.replace(/[ '-]+/g,'')].map(c=>[c,'letter']):[];
  }
  let coach=null;
  function cueMatch(step,n,letter){
    const [target,key]=step;
    if(key==='letter')return letter===target;
    if(!n.faceVisible)return false;
    return key?!!n[key]:!n.browRaise&&!n.browFurrow&&!n.headShake;
  }
  function coachFrame(input){
    if(!coach||!ui('coach').open)return;
    const step=coach.steps[coach.index];
    const spelling=step[1]==='letter';
    const letter=spelling && input.domHand && !input.occluded && alphabetProposal(input.domHand,state.indexTrail,state.pinkyTrail);
    const match=cueMatch(step,state.nmm,letter);
    const status=ui('coachStatus');
    const message=match?'Cue seen · tap Next when ready':spelling?'Camera guess · '+(letter||'—'):
      state.nmm.faceVisible?'Watch the expression strip above':'Bring your face into view';
    if(status.textContent!==message)status.textContent=message;
    status.classList.toggle('seen',match);
  }
  function drawCoach(){
    const {steps,index}=coach;
    const [target,key]=steps[index];
    const hint=key==='letter'?({J:'Trace a J with your pinky',Z:'Trace a Z with your index finger'}[target]||
      (index && steps[index-1][0]===target?'Repeat this letter with a small shift':'Fingerspell this letter')):cueNames[key]||'Relax brows and head';
    ui('coachStep').textContent=(index+1)+' / '+steps.length+'  ·  '+hint;
    ui('coachTarget').textContent=target;
    ui('coachStatus').textContent='Use Start Camera for optional feedback';
    ui('coachStatus').classList.remove('seen');
    ui('coachNext').textContent=index+1===steps.length?'Restart':'Next';
    ui('coachBack').disabled=index===0;
  }
  function setupCoach(){
    const select=ui('lesson');
    lessons.forEach(([name],i)=>select.add(new Option(name,String(i))));
    function choose(){
      const [,english,steps,page]=lessons[Number(select.value)];
      coach={steps,index:0};
      ui('coachPhrase').textContent=english+' · '+steps.map(s=>s[0]).join(' / ');
      ui('lessonLink').hidden=!page;
      ui('lessonLink').href=page?'https://www.handspeak.com/topic/'+page+'/':'https://www.handspeak.com/';
      ui('addExample').hidden=false;
      drawCoach();
    }
    select.onchange=choose;
    choose();
    ui('coachNext').onclick=()=>{coach.index=(coach.index+1)%coach.steps.length;drawCoach();};
    ui('coachBack').onclick=()=>{coach.index=Math.max(0,coach.index-1);drawCoach();};
    ui('addExample').onclick=()=>{
      pushUndoSnapshot();
      state.glossTokens.push(...lessonTokens(coach.steps));
      renderTranscripts();
      showToast('Example added to gloss');
    };
    ui('spellForm').onsubmit=e=>{
      e.preventDefault();
      const word=ui('spellTarget').value.trim().toUpperCase();
      const steps=practiceSteps(word);
      if(!steps.length)return showToast('Use letters A–Z, spaces, hyphens or apostrophes.');
      coach={steps,index:0};
      select.selectedIndex=-1;
      ui('coachPhrase').textContent='Fingerspelling · '+word;
      ui('lessonLink').hidden=ui('addExample').hidden=true;
      drawCoach();
    };
    ui('neutralFace').onclick=()=>{
      if(!startCalibration(state.nmm))return showToast('Start the camera and face it first.');
      ui('calibration').textContent='Hold a relaxed face for 12 frames';
    };
  }
  function startCalibration(n){
    if(!n.faceVisible)return false;
    n.samples=[];
    return true;
  }
  function sampleFace(n,gap,ratio){
    if(!n.samples||!(gap>0&&ratio>0))return;
    n.samples.push([gap,ratio]);
    if(n.samples.length===12){
      const median=k=>n.samples.map(s=>s[k]).sort((a,b)=>a-b)[6];
      n.base=median(0);
      n.eyeBase=median(1);
      n.extremeSince=null;
      n.samples=null;
      n.browRaise=n.browFurrow=false;
    }
  }
  function measureFace(face,n){
    const pair=(a,b)=>face?.[a]&&face[b]?dist3(face[a],face[b]):null;
    const mouth=pair(13,14),width=pair(61,291);
    n.mouthOpen=!!(width && mouth/width>.32);
    n.lipRound=!!(width && mouth/width>.63 && width<.72*pair(33,263));
    const eyes=[[159,145,33,133],[386,374,362,263]].map(([a,b,c,d])=>{
      const w=pair(c,d),gap=pair(a,b);
      return w && gap!=null ? gap/w : null;
    });
    const ratio=eyes.every(v=>v!=null)?(eyes[0]+eyes[1])/2:null;
    if(n.samples && !(face?.[1]&&face[10]&&face[152]))n.samples=[];
    if(face?.[1]&&face[10]&&face[152])sampleFace(n,n.gap,ratio);
    n.eyeWide=ratio!=null && ratio>(n.eyeBase?n.eyeBase*1.35:.41);
    n.squint=ratio!=null && ratio<(n.eyeBase?n.eyeBase*.55:.15);
    n.faceVisible=!!(face?.[10]&&face[1]&&face[152]);
  }

  function expressionText(tokens){
    const runs=[];
    for(const t of tokens){
      const cue=(t.cues||[]).map(k=>cueNames[k]).join(' + ');
      const previous=runs.at(-1);
      if(previous && previous.cue===cue)previous.words.push(t.text);
      else runs.push({cue,words:[t.text]});
    }
    return runs.map(({cue,words})=>cue?'['+cue+'] ('+words.join(' ')+')':words.join(' ')).join(' ').replace(/\s+([.?!])/g,'$1');
  }

  function addGloss(text){
    const words=text.trim().toUpperCase().split(/\s+/).filter(Boolean);
    if(!words.length)return;
    pushUndoSnapshot();
    for(const word of words)state.glossTokens.push({text:word,isSpelled:false,cues:currentCues()});
    renderTranscripts();
  }

  function editCueRange(start,end,cues){
    if(!Number.isInteger(start)||!Number.isInteger(end)||start<1||start>end||end>state.glossTokens.length)
      return showToast('Choose a valid range of gloss entries.');
    pushUndoSnapshot();
    for(let i=start-1;i<end;i++)state.glossTokens[i].cues=[...cues];
    renderCueTrack();
  }

  function renderCueTrack(){
    const tokens=state.glossTokens;
    ui('glossCount').textContent=tokens.length+' entries';
    ui('cueTrack').textContent=tokens.some(t=>t.cues?.length)?expressionText(tokens):'Expressions will appear here with the gloss.';
    ui('cueTrack').scrollTop=ui('cueTrack').scrollHeight;
    for(const id of ['cueFrom','cueTo'])ui(id).max=tokens.length;
    ui('cueFrom').value=ui('cueTo').value=tokens.length||1;
  }

  function bankWords(category,query){
    const personal=[...state.customDictionary,...Object.keys(state.customSigns)];
    const list=category==='Personal'?personal:bank[category]||[...vocabulary,...personal];
    return [...new Set(list)].filter(w=>w.includes(query.trim().toUpperCase()));
  }
  function renderBank(){
    const result=bankWords(ui('wordGroup').value,ui('glossInput').value);
    ui('wordCount').textContent=result.length+' matches';
    const list=ui('wordList');
    list.replaceChildren();
    let offset=0;
    function page(){
      for(const word of result.slice(offset,offset+36)){
        const b=document.createElement('button');
        b.type='button';b.textContent=word;
        b.onclick=()=>{addGloss(word);ui('glossInput').value='';renderBank();};
        list.append(b);
      }
      offset+=36;
      ui('moreWords').hidden=offset>=result.length;
    }
    ui('moreWords').onclick=page;
    page();
  }

  let glossReady=false;
  function setupGloss(){
    setupCoach();
    glossReady=true;
    for(const name of [...Object.keys(bank),'Personal'])ui('wordGroup').add(new Option(name,name));
    for(const ch of LETTERS){
      const b=document.createElement('button');
      b.textContent=ch;b.type='button';
      b.onclick=()=>commitSignToken(ch,'LETTER');
      ui('letterKeys').append(b);
    }
    for(const [key,name] of Object.entries(cueNames)){
      const b=document.createElement('button');
      b.type='button';b.textContent=name;b.setAttribute('aria-pressed','false');
      b.onclick=()=>{
        if(manualCues.has(key))manualCues.delete(key);else manualCues.add(key);
        b.setAttribute('aria-pressed',String(manualCues.has(key)));
        ui('cueStatus').textContent=manualCues.size?'Adding '+[...manualCues].map(k=>cueNames[k]).join(', '):'Camera cues only';
      };
      ui('cueChoices').append(b);
    }
    ui('resetCues').onclick=()=>{
      for(const b of ui('cueChoices').querySelectorAll('[aria-pressed="true"]'))b.click();
    };
    ui('applyCues').onclick=()=>editCueRange(ui('cueFrom').valueAsNumber,ui('cueTo').valueAsNumber,manualCues);
    ui('copyGloss').onclick=async()=>{
      try{await navigator.clipboard.writeText(expressionText(state.glossTokens));showToast('Copied gloss with expressions');}
      catch{showToast('Select the gloss or expression line to copy it.');}
    };
    const input=ui('glossInput');
    input.oninput=renderBank;
    ui('wordGroup').onchange=renderBank;
    ui('glossForm').onsubmit=e=>{e.preventDefault();addGloss(input.value);input.value='';renderBank();};
    ui('trainWord').onclick=()=>{
      const word=input.value.trim().toUpperCase();
      if(!validTrainingLabel(word))return showToast('Enter one training label, up to 40 characters.');
      document.querySelector('[data-tab="tabTrainer"]').click();
      el.customSignInput.value=word;
      el.customSignInput.focus();
    };
    ui('letterSpace').onclick=()=>{insertWordBoundary();renderTranscripts();};
    ui('letterDelete').onclick=()=>{
      const last=state.glossTokens.at(-1);
      if(!last?.isSpelled)return;
      pushUndoSnapshot();
      last.text=last.text.slice(0,-1);
      if(!last.text)state.glossTokens.pop();
      renderTranscripts();
    };
    renderBank();
    renderCueTrack();
  }

  // DOM References
  const el = {
    insecureBanner: document.getElementById("insecureBanner"),
    btnStartCam: document.getElementById("btnStartCam"),
    camDot: document.getElementById("camDot"),
    camBtnLabel: document.getElementById("camBtnLabel"),
    btnFlipCam: document.getElementById("btnFlipCam"),
    btnHudFlip: document.getElementById("btnHudFlip"),
    camFacingLabel: document.getElementById("camFacingLabel"),
    btnComplexity: document.getElementById("btnComplexity"),
    webcam: document.getElementById("webcam"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    cameraPlaceholder: document.getElementById("cameraPlaceholder"),
    fsmDot: document.getElementById("fsmDot"),
    fsmStateText: document.getElementById("fsmStateText"),
    bodyZoneText: document.getElementById("bodyZoneText"),
    qualityText: document.getElementById("qualityText"),
    nmmBrowRaise: document.getElementById("nmmBrowRaise"),
    nmmHead: document.getElementById("nmmHead"),
    nmmHands: document.getElementById("nmmHands"),
    liveSignLabel: document.getElementById("liveSignLabel"),
    liveSignSource: document.getElementById("liveSignSource"),
    liveConfidenceText: document.getElementById("liveConfidenceText"),
    holdProgressBar: document.getElementById("holdProgressBar"),
    validatedAccuracyBadge: document.getElementById("validatedAccuracyBadge"),
    queueChipsContainer: document.getElementById("queueChipsContainer"),
    btnUndo: document.getElementById("btnUndo"),
    pauseTimerText: document.getElementById("pauseTimerText"),
    glossOutput: document.getElementById("glossOutput"),
    englishOutput: document.getElementById("englishOutput"),
    btnRefreshEnglish: document.getElementById("btnRefreshEnglish"),
    btnCopyEnglish: document.getElementById("btnCopyEnglish"),
    btnSpeakEnglish: document.getElementById("btnSpeakEnglish"),
    btnAddSpace: document.getElementById("btnAddSpace"),
    btnAddPeriod: document.getElementById("btnAddPeriod"),
    btnBackspace: document.getElementById("btnBackspace"),
    btnClearAll: document.getElementById("btnClearAll"),
    customSignInput: document.getElementById("customSignInput"),
    btnRecordTake: document.getElementById("btnRecordTake"),
    recordStatusText: document.getElementById("recordStatusText"),
    recordFrameCount: document.getElementById("recordFrameCount"),
    recordProgressBar: document.getElementById("recordProgressBar"),
    savedSignCount: document.getElementById("savedSignCount"),
    savedSignsList: document.getElementById("savedSignsList"),
    btnExportJson: document.getElementById("btnExportJson"),
    importJsonInput: document.getElementById("importJsonInput"),
    practiceTargetWord: document.getElementById("practiceTargetWord"),
    practiceFeedback: document.getElementById("practiceFeedback"),
    btnStartPractice: document.getElementById("btnStartPractice"),
    btnSimPracticeHit: document.getElementById("btnSimPracticeHit"),
    btnSkipPractice: document.getElementById("btnSkipPractice"),
    statPassed: document.getElementById("statPassed"),
    statTotal: document.getElementById("statTotal"),
    statRate: document.getElementById("statRate"),
    confusionMatrixContainer: document.getElementById("confusionMatrixContainer"),
    btnTrainTfjs: document.getElementById("btnTrainTfjs"),
    tfjsModelStatus: document.getElementById("tfjsModelStatus"),
    tfjsTrainLog: document.getElementById("tfjsTrainLog"),
    onnxFileInput: document.getElementById("onnxFileInput"),
    onnxLabelsInput: document.getElementById("onnxLabelsInput"),
    onnxModelStatus: document.getElementById("onnxModelStatus"),
    confGateVal: document.getElementById("confGateVal"),
    confGateSlider: document.getElementById("confGateSlider"),
    dwellVal: document.getElementById("dwellVal"),
    dwellSlider: document.getElementById("dwellSlider"),
    customDictInput: document.getElementById("customDictInput"),
    btnAddDictWord: document.getElementById("btnAddDictWord"),
    btnConversationMode: document.getElementById("btnConversationMode"),
    conversationModal: document.getElementById("conversationModal"),
    btnCloseConv: document.getElementById("btnCloseConv"),
    btnConvUndo: document.getElementById("btnConvUndo"),
    btnConvSpeak: document.getElementById("btnConvSpeak"),
    btnConvClear: document.getElementById("btnConvClear"),
    convBigCaption: document.getElementById("convBigCaption"),
    convGlossSub: document.getElementById("convGlossSub"),
    btnPartnerMic: document.getElementById("btnPartnerMic"),
    partnerReplyBox: document.getElementById("partnerReplyBox"),
    toast: document.getElementById("toast")
  };

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.toast.classList.remove("show"), 2600);
  }

  // ==========================================================================
  // 1. IndexedDB Persistence for Multi-Take Motion Sequences
  // ==========================================================================
  function openDB() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = (e) => {
        const db = e.target.result;
        if (!db.objectStoreNames.contains(DB_STORE)) {
          db.createObjectStore(DB_STORE, { keyPath: "label" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function loadCustomSignsFromDB() {
    try {
      const db = await openDB();
      const tx = db.transaction(DB_STORE, "readonly");
      const store = tx.objectStore(DB_STORE);
      const all = await new Promise((res, rej) => {
        const r = store.getAll();
        r.onsuccess = () => res(r.result || []);
        r.onerror = () => rej(r.error);
      });
      state.customSigns = {};
      for (const item of all) {
        state.customSigns[item.label] = item;
      }
      libraryRevision++;
      renderSavedSignsList();
    if(glossReady)renderBank();
    } catch (err) {
      console.warn("IndexedDB load fallback:", err);
    }
  }

  async function saveSignToDB(signObj) {
    libraryRevision++;
    state.customSigns[signObj.label] = signObj;
    renderSavedSignsList();
    if(glossReady)renderBank();
    try {
      const db = await openDB();
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).put(signObj);
    } catch (err) {
      console.warn("IndexedDB write warning:", err);
    }
  }

  async function deleteSignFromDB(label) {
    libraryRevision++;
    delete state.customSigns[label];
    renderSavedSignsList();
    if(glossReady)renderBank();
    try {
      const db = await openDB();
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).delete(label);
    } catch (err) {
      console.warn("IndexedDB delete warning:", err);
    }
  }

  function renderSavedSignsList() {
    const keys = Object.keys(state.customSigns).sort();
    el.savedSignCount.textContent = String(keys.length);
    if (!keys.length) {
      el.savedSignsList.innerHTML = `<p class="muted-hint">No custom motion takes recorded yet. Record your first sign above.</p>`;
      return;
    }
    el.savedSignsList.innerHTML = keys.map((label) => {
      const item = state.customSigns[label];
      const count = item.takes.length;
      const qualityNote=count>=3?"Ready for calibration":count===2?"Ready for training":"Record one more take to train";
      return `
        <div class="saved-sign-item">
          <div class="saved-sign-meta">
            <strong>${escapeHtml(label)}</strong>
            <span>${count} motion take(s) &bull; ${qualityNote}</span>
          </div>
          <button class="btn btn-xs btn-danger" data-del-sign="${escapeHtml(label)}" type="button">Delete</button>
        </div>
      `;
    }).join("");

    el.savedSignsList.querySelectorAll("[data-del-sign]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const lbl = btn.getAttribute("data-del-sign");
        deleteSignFromDB(lbl);
        showToast(`Deleted custom sign "${lbl}"`);
      });
    });
  }

  // ==========================================================================
  // 2. iOS Safari Camera & MediaPipe Holistic Controller
  // ==========================================================================
  function stopActiveStream() {
    state.generation++;
    if(glossReady){ui("calibration").textContent="Set a neutral face after starting the camera.";drawCoach();}
    state.spelling={};
    state.activeFrame?.cancel?.();
    state.activeFrame?.finish();
    state.activeFrame=null;
    state.isProcessingFrame=false;
    retireTracker();
    state.wasDual=false;
    ui('ranking').textContent='';
    ui('faceCues').textContent='Camera expressions · waiting for face';
    Object.assign(state,{observedAt:null,dropout:false,neutralSince:null,missingSince:null,
      lastHandSeenTime:0,candidateStartTime:0,v6Buffer:[],frameBuffer:[],indexTrail:[],pinkyTrail:[],side:null,
      candidateLabel:null,lockedLabel:null,isRecordingTake:false,recordedFrames:[],
      nmm:{browRaise:false,browFurrow:false,headShake:false,headNod:false,noseXHistory:[],noseYHistory:[]}});
    el.btnRecordTake.disabled=false;
    setFsmState("IDLE");
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    if (state.stream) {
      state.stream.getTracks().forEach((track) => {
        try { track.stop(); } catch (_) {}
      });
      state.stream = null;
    }
    el.webcam.srcObject = null;
  }

  function applyMirroring() {
    const shouldMirror = state.facingMode === "user";
    el.webcam.classList.toggle("mirrored", shouldMirror);
    el.overlayCanvas.classList.toggle("mirrored", shouldMirror);
    el.camFacingLabel.textContent = shouldMirror ? "Front" : "Rear";
  }

  async function initHolisticIfNeeded() {
    if (state.holistic) return;
    if (typeof Holistic === "undefined") {
      throw new Error("MediaPipe Holistic script failed to load. Check internet connection.");
    }
    state.holistic = new Holistic({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/${file}`
    });
    state.holistic.setOptions({
      modelComplexity: state.liteMode ? 0 : 1,
      smoothLandmarks: true,
      enableSegmentation: false,
      refineFaceLandmarks: false,
      minDetectionConfidence: 0.55,
      minTrackingConfidence: 0.55
    });
    const owner=state.holistic;
    owner.onResults(results => {
      if(owner!==state.holistic)return;
      const frame=state.activeFrame;
      if(!frame)return;
      const work=frame.generation===state.generation ? onHolisticResults(results,frame) : Promise.resolve();
      work.then(()=>frame.finish(),error=>frame.finish(error));
      return work;
    });
  }

  function retireTracker(){
    const old=state.holistic;
    state.holistic=null;
    if(old?.close)Promise.resolve().then(()=>old.close()).catch(console.warn);
  }

  async function processFrame(generation){
    if(!state.holistic)await initHolisticIfNeeded();
    if(generation!==state.generation)return;
    let finish,timer;
    const completed=new Promise(resolve=>{finish=resolve;});
    let cancel;
    const cancellation=new Promise(resolve=>{cancel=resolve;});
    const frame=state.activeFrame={generation,finish,cancel};
    try {
      const timeout=new Promise((_,reject)=>{
        timer=setTimeout(()=>reject(Error('Tracking timed out')),3000);
      });
      const sent=Promise.resolve(state.holistic.send({image:el.webcam}));
      sent.catch(()=>{});
      const checked=completed.then(error=>{if(error)throw error;});
      await Promise.race([Promise.all([sent,checked]),timeout,cancellation]);
    } catch(error){
      if(state.activeFrame===frame){
        state.candidateLabel=null;
        state.candidateStartTime=0;
        retireTracker();
      }
      throw error;
    } finally {
      clearTimeout(timer);
      if(state.activeFrame===frame)state.activeFrame=null;
    }
  }

  async function startCamera() {
    if (!window.isSecureContext) {
      el.insecureBanner.classList.remove("hidden");
      showToast("HTTPS required on iPhone Safari for camera access.");
      return;
    }

    stopActiveStream();
    const generation=state.generation;
    try {
      await initHolisticIfNeeded();
      if(generation!==state.generation)return;

      // Explicit iOS Safari attributes
      el.webcam.setAttribute("playsinline", "");
      el.webcam.setAttribute("webkit-playsinline", "");
      el.webcam.muted = true;
      el.webcam.autoplay = true;

      const constraints = {
        audio: false,
        video: {
          facingMode: { ideal: state.facingMode },
          width: { ideal: 640 },
          height: { ideal: 480 }
        }
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      if(generation!==state.generation){
        stream.getTracks().forEach(track=>track.stop());
        return;
      }
      state.stream = stream;
      el.webcam.srcObject = stream;
      await el.webcam.play();
      if(generation!==state.generation)return;

      applyMirroring();
      state.camRunning = true;
      el.camDot.classList.add("active");
      el.camBtnLabel.textContent = "Stop Camera";
      el.cameraPlaceholder.classList.add("hidden");
      el.qualityText.textContent = "Tracking Active";

      const processLoop = async () => {
        if (generation !== state.generation) return;
        if (!state.camRunning) return;
        if (!state.isProcessingFrame && el.webcam.readyState >= 2) {
          state.isProcessingFrame = true;
          try {
            await processFrame(generation);
          } catch (e) {
            console.warn("Holistic frame skip:", e);
          } finally {
            if(generation===state.generation)state.isProcessingFrame=false;
          }
        }
        if (generation === state.generation) state.rafId = requestAnimationFrame(processLoop);
      };
      state.rafId = requestAnimationFrame(processLoop);
      showToast(`Camera started (${state.facingMode === "user" ? "Front" : "Rear"})`);
    } catch (err) {
      if(generation!==state.generation)return;
      stopActiveStream();
      console.error("Camera error:", err);
      showToast("Camera permission denied or unavailable. Use Simulator bar to test.");
      state.camRunning = false;
      el.camDot.classList.remove("active");
      el.camBtnLabel.textContent = "Start Camera";
    }
  }

  function stopCamera() {
    state.camRunning = false;
    stopActiveStream();
    el.camDot.classList.remove("active");
    el.camBtnLabel.textContent = "Start Camera";
    el.cameraPlaceholder.classList.remove("hidden");
    el.qualityText.textContent = "Standby";
    setFsmState("IDLE");
  }

  async function flipCamera() {
    state.facingMode = state.facingMode === "user" ? "environment" : "user";
    applyMirroring();
    if (state.camRunning) {
      await startCamera();
    } else {
      showToast(`Switched to ${state.facingMode === "user" ? "Front" : "Rear"} camera`);
    }
  }

  function toggleComplexity() {
    state.liteMode = !state.liteMode;
    el.btnComplexity.textContent = state.liteMode ? "Lite Mode" : "High Detail";
    if (state.holistic) {
      state.holistic.setOptions({ modelComplexity: state.liteMode ? 0 : 1 });
    }
    showToast(state.liteMode ? "Switched to Mobile Lite Mode" : "Switched to High Detail Mode");
  }

  // ==========================================================================
  // 3. 64-Float Holistic Feature Extractor & Non-Manual Markers
  // ==========================================================================
  function dist3(a, b) {
    if (!a || !b) return 0;
    const dx = a.x - b.x;
    const dy = a.y - b.y;
    const dz = (a.z || 0) - (b.z || 0);
    return Math.hypot(dx, dy, dz);
  }

  function makeEngine(state){
    // v6 channels remain anatomical even when the legacy dominant hand changes.
  function track(results, ms) {
    // Preserve anatomical features during occlusion without splicing the other hand into a take.
    const both = results.leftHandLandmarks && results.rightHandLandmarks;
    const elapsed = state.observedAt==null ? Infinity : ms-state.observedAt;
    const held = state.side && !results[state.side==='L'?'leftHandLandmarks':'rightHandLandmarks']
      && elapsed>=0 && elapsed<=HAND_DROP_GRACE_MS && state.wasDual;
    const input=extractHolisticFeatureVector(results,ms);
    const pose=results.poseLandmarks||[];
    const a=pose[11], b=pose[12];
    const scale=a&&b ? Math.max(.06,dist3(a,b)) : .25;
    const center=a&&b ? {x:(a.x+b.x)/2,y:(a.y+b.y)/2,z:((a.z||0)+(b.z||0))/2} : {x:.5,y:.65,z:0};
    const f=new Float32Array(161);
    function point(p,o,i){
      if(!p)return;
      f[i]=(p.x-o.x)/scale;
      f[i+1]=(p.y-o.y)/scale;
      f[i+2]=((p.z||0)-(o.z||0))/scale;
    }
    [0,11,12,13,14,15,16,23,24].forEach((id,i)=>point(pose[id],center,i*3));
    const history=state.v6Buffer;
    const prev=history.at(-1);
    if(prev && (ms<prev.ms || ms-prev.ms>750))history.length=0;
    const frame={ms,f,raw:[false,false],speed:null};
    if(history.length && pose[15] && pose[16] && prev.wrists){
      frame.speed=(dist3(prev.wrists[0],pose[15])+dist3(prev.wrists[1],pose[16]))*1000/scale/Math.max(1,ms-prev.ms);
    }
    if(pose[15]&&pose[16])frame.wrists=[pose[15],pose[16]];
    const hands=[results.leftHandLandmarks,results.rightHandLandmarks];
    hands.forEach((hand,k)=>{
      if(!hand || hand.length!==21)return;
      const offset=27+63*k;
      hand.forEach((p,i)=>point(p,hand[0],offset+3*i));
      frame.raw[k]=true;
      f[153+k]=1;
      // Only close a gap when both endpoints are real and on the same side.
      let j=history.length-1;
      while(j>=0 && !history[j].raw[k])j--;
      if(j<0 || ms<=history[j].ms || ms-history[j].ms>150)return;
      const start=history[j];
      for(const mid of history.slice(j+1)){
        const t=(mid.ms-start.ms)/(ms-start.ms);
        for(let n=offset;n<offset+63;n++)mid.f[n]=start.f[n]*(1-t)+f[n]*t;
        mid.f[153+k]=.5;
      }
    });
    f.set(input.feat.subarray(56,60),155);
    const face=results.faceLandmarks;
    if(face?.[13]&&face[14]&&face[10]&&face[152]){
      f[159]=dist3(face[13],face[14])/Math.max(.05,dist3(face[10],face[152]));
    }
    f[160]=Number(Boolean(face?.[10]&&face[152]&&face[1]));
    history.push(frame);
    keepWindow(history,ms,Math.max(24,state.onnxShape[1]));
    const side=input.domHand ? (input.domHand===hands[0]?'L':'R') : null;
    if (held && side) return {...input,frame,occluded:true};
    if (state.side && (elapsed<0 || elapsed>750 || (side && side!==state.side) ||
        ((!side || state.dropout) && elapsed>HAND_DROP_GRACE_MS))) {
      state.side=null;
      if(state.isRecordingTake)state.recordedFrames=[];
      state.wasDual=false;
      state.spelling={};
      state.frameBuffer.length=state.indexTrail.length=state.pinkyTrail.length=0;
      state.candidateLabel=null;
      state.candidateStartTime=0;
    }
    state.dropout=!side;
    if(side){
      state.wasDual=Boolean(both);state.side=side;state.observedAt=ms;
      state.frameBuffer.push({ms,feat:input.feat,hand:canonicalizeFingerspellingHand(input.domHand,side)});
      keepWindow(state.frameBuffer,ms,Math.max(24,state.onnxShape[1]));
      for(const [trail,id] of [[state.indexTrail,8],[state.pinkyTrail,20]]){
        const {x,y}=input.domHand[id];
        if(trail.length && ms<trail.at(-1).ms)trail.length=0;
        trail.push({x,y,ms,scale:Math.max(.04,dist3(input.domHand[0],input.domHand[9]))});
        while(trail.length>150 || ms-trail[0].ms>1200)trail.shift();
      }
    }
    return {...input,frame};
  }

  function extractHolisticFeatureVector(results,ms=performance.now()) {
    const feat = new Float32Array(FEAT_DIM);
    const pose = results.poseLandmarks;
    const face = results.faceLandmarks;
    const rightHand = results.rightHandLandmarks;
    const leftHand = results.leftHandLandmarks;

    // Shoulder normalization
    let shoulderCenter = { x: 0.5, y: 0.65, z: 0 };
    let shoulderWidth = 0.25;
    if (pose && pose[11] && pose[12]) {
      shoulderCenter = {
        x: (pose[11].x + pose[12].x) * 0.5,
        y: (pose[11].y + pose[12].y) * 0.5,
        z: ((pose[11].z || 0) + (pose[12].z || 0)) * 0.5
      };
      shoulderWidth = Math.max(0.06, dist3(pose[11], pose[12]));
    }

    const preferLeft=state.dominantHand==='LEFT'||(state.dominantHand==='AUTO'&&state.side==='L');
    const domHand=preferLeft ? leftHand||rightHand : rightHand||leftHand;
    const secHand = rightHand && leftHand ? (preferLeft?rightHand:leftHand) : null;

    // [0..23]: Dominant hand normalized fingertip + MCP relative positions (8 key landmarks x 3)
    const keyIdx = [0, 4, 5, 8, 9, 12, 16, 20];
    if (domHand) {
      const wrist = domHand[0];
      const palmScale = Math.max(0.04, dist3(wrist, domHand[9]));
      keyIdx.forEach((idx, i) => {
        const lm = domHand[idx];
        feat[i * 3] = (lm.x - wrist.x) / palmScale;
        feat[i * 3 + 1] = (lm.y - wrist.y) / palmScale;
        feat[i * 3 + 2] = ((lm.z || 0) - (wrist.z || 0)) / palmScale;
      });
    }

    // [24..47]: Secondary hand normalized positions (8 key landmarks x 3)
    if (secHand) {
      const wrist = secHand[0];
      const palmScale = Math.max(0.04, dist3(wrist, secHand[9]));
      keyIdx.forEach((idx, i) => {
        const lm = secHand[idx];
        feat[24 + i * 3] = (lm.x - wrist.x) / palmScale;
        feat[24 + i * 3 + 1] = (lm.y - wrist.y) / palmScale;
        feat[24 + i * 3 + 2] = ((lm.z || 0) - (wrist.z || 0)) / palmScale;
      });
    }

    // [48..55]: Body-relative wrist positions & inter-hand proximity
    if (domHand) {
      feat[48] = (domHand[0].x - shoulderCenter.x) / shoulderWidth;
      feat[49] = (domHand[0].y - shoulderCenter.y) / shoulderWidth;
      feat[50] = ((domHand[0].z || 0) - shoulderCenter.z) / shoulderWidth;
    }
    if (secHand) {
      feat[51] = (secHand[0].x - shoulderCenter.x) / shoulderWidth;
      feat[52] = (secHand[0].y - shoulderCenter.y) / shoulderWidth;
      feat[53] = ((secHand[0].z || 0) - shoulderCenter.z) / shoulderWidth;
    }
    if (domHand && secHand) {
      feat[54] = dist3(domHand[0], secHand[0]) / shoulderWidth;
      feat[55] = dist3(domHand[8], secHand[8]) / shoulderWidth;
    } else {
      feat[54] = 2.0;
      feat[55] = 2.0;
    }

    // [56..63]: Non-Manual Markers (Eyebrow elevation, headshake/nod velocity, hand count)
    let bodyZone = "Neutral";
    if (face && face[10] && face[152] && face[1]) {
      const faceHeight = Math.max(0.05, dist3(face[10], face[152]));
      const eyes=face[33]&&face[263];
      const norm=eyes?Math.max(.04,dist3(face[33],face[263])):faceHeight;
      const gaps=[];
      for(const [a,b] of [[159,105],[386,334]])
        if(face[a]&&face[b])gaps.push(dist3(face[a],face[b])/norm);
      const n=state.nmm;
      n.gap=null;
      if(gaps.length){
        const gap=gaps.reduce((a,b)=>a+b)/gaps.length;
        n.gap=gap;
        n.base ??= gap;
        n.browRaise=gap>n.base*1.18;
        n.browFurrow=gap<n.base*.8;
        if(n.browRaise||n.browFurrow){
          n.extremeSince ??= ms;
          if(ms-n.extremeSince>2500)n.base+=.02*(gap-n.base);
        } else {
          n.extremeSince=null;
          n.base+=.04*(gap-n.base);
        }
      } else n.browRaise=n.browFurrow=false;
      const angle=eyes?Math.atan2(face[263].y-face[33].y,face[263].x-face[33].x):0;
      const dx=(face[1].x-face[10].x)/faceHeight,dy=(face[1].y-face[10].y)/faceHeight;
      const c=Math.cos(angle),s=Math.sin(angle);
      for(const [arr,v] of [[n.noseXHistory,c*dx+s*dy],[n.noseYHistory,c*dy-s*dx]]){
        if(arr.length && ms<arr.at(-1).ms)arr.length=0;
        arr.push({ms,v});
        while(ms-arr[0].ms>750)arr.shift();
      }
      state.nmm.headShake = detectOscillation(state.nmm.noseXHistory, 0.045);
      state.nmm.headNod = detectOscillation(state.nmm.noseYHistory, 0.045);

      feat[56] = state.nmm.browRaise ? 1 : 0;
      feat[57] = state.nmm.browFurrow ? 1 : 0;
      feat[58] = state.nmm.headShake ? 1 : 0;
      feat[59] = state.nmm.headNod ? 1 : 0;

      // Determine signing body zone relative to face/chin/chest
      if (domHand) {
        const hy = domHand[8].y;
        if (hy < face[1].y) bodyZone = "Forehead";
        else if (hy < face[152].y + faceHeight * 0.25) bodyZone = "Chin";
        else if (hy < shoulderCenter.y + shoulderWidth * 0.4) bodyZone = "Chest";
      }
    } else {
      Object.assign(state.nmm,{browRaise:false,browFurrow:false,headShake:false,headNod:false,
        noseXHistory:[],noseYHistory:[]});
    }

    const handCount = (rightHand ? 1 : 0) + (leftHand ? 1 : 0);
    feat[60] = handCount / 2;
    feat[61] = bodyZone === "Forehead" ? 1 : 0;
    feat[62] = bodyZone === "Chin" ? 1 : 0;
    feat[63] = bodyZone === "Chest" ? 1 : 0;

    measureFace(face,state.nmm);
    return { feat, domHand, secHand, handCount, bodyZone, face };
  }

  function detectOscillation(arr, threshold) {
    if (arr.length < 5 || arr.at(-1).ms-arr[0].ms<180) return false;
    arr=arr.map(p=>p.v);
    let turns = 0;
    let prevDir = 0;
    const minVal = Math.min(...arr);
    const maxVal = Math.max(...arr);
    if (maxVal - minVal < threshold) return false;
    for (let i = 1; i < arr.length; i++) {
      const diff = arr[i] - arr[i - 1];
      if (Math.abs(diff) < 0.004) continue;
      const dir = diff > 0 ? 1 : -1;
      if (prevDir !== 0 && dir !== prevDir) turns++;
      prevDir = dir;
    }
    return turns >= 2;
  }

  // ==========================================================================
  // 4. Parallel 1-Hand & 2-Hand Classifier + DTW + TF.js + ONNX
  // ==========================================================================
  function fingerExtended(hand, tipIdx, pipIdx, mcpIdx) {
    const wrist = hand[0];
    return dist3(hand[tipIdx], wrist) > dist3(hand[pipIdx], wrist) * 1.12 &&
           dist3(hand[tipIdx], wrist) > dist3(hand[mcpIdx], wrist) * 1.25;
  }

  // Experimental isolated-letter proposals. Project the thumb on the knuckle row
  // to keep the same finger order for either hand.
  function alphabetProposal(h,indexTrail,pinkyTrail){
    if(!h || h.length!==21)return null;
    const scale=Math.max(.04,dist3(h[0],h[9]));
    const d=(a,b)=>dist3(h[a],h[b])/scale;
    const [i,m,r,p]=[8,12,16,20].map(t=>d(t,t-3)>.59 && d(t,0)>d(t-2,0)*1.06);
    const dx=(h[8].x-h[5].x)/scale,dy=(h[8].y-h[5].y)/scale;
    const horizontal=Math.abs(dx)>.5 && Math.abs(dx)>1.5*Math.abs(dy);
    const row=[h[17].x-h[5].x,h[17].y-h[5].y];
    const project=k=>((h[k].x-h[5].x)*row[0]+(h[k].y-h[5].y)*row[1])/
      Math.max(.00001,row[0]**2+row[1]**2);
    const thumb=project(4),out=d(4,5)>.67 && (thumb<-.12 || Math.abs(row[0])<scale*.24);
    if(i&&!m&&!r&&!p && detectZTrajectory(indexTrail))return 'Z';
    if(!i&&!m&&!r&&p && detectJTrajectory(pinkyTrail))return 'J';
    if(m&&r&&p && d(4,8)<.34)return 'F';
    if(i&&m&&r&&p)return 'B';
    if(i&&m&&r&&!p)return 'W';
    if(!i&&!m&&!r&&p)return out?'Y':'I';
    if(i&&m&&!r&&!p){
      if(dy>.42 || (h[12].y-h[9].y)/scale>.6)return 'P';
      if(horizontal)return 'H';
      if(project(8)>project(12)+.03)return 'R';
      if(d(4,6)<.46 && d(4,10)<.55 && d(8,12)>.35)return 'K';
      return d(8,12)>.36?'V':'U';
    }
    if(i&&!m&&!r&&!p){
      if(dy>.46)return 'Q';
      if(horizontal)return 'G';
      return out?'L':'D';
    }
    if(i||m||r||p)return null;
    if(d(6,0)>1.26 && d(8,0)<d(6,0)-.12 && d(8,5)>.26)return 'X';
    if(d(4,8)<.32 && d(8,5)>.32)return 'O';
    if(d(4,8)>.45 && d(8,5)>.37 && d(12,9)>.32 && d(6,0)>1.12)return 'C';
    if(h[4].z<=h[6].z && [8,12,16].every(t=>d(t,4)<.53) && d(8,5)<.36)return 'E';
    if(out||thumb<-.08)return 'A';
    if(h[4].z>h[6].z && thumb>.02 && thumb<1.05)
      return thumb<.33?'T':thumb<.66?'N':'M';
    return 'S';
  }

  function anchoredWord(h,face){
    if(!h||!face?.[10]||!face[152])return null;
    const size=dist3(face[10],face[152]);
    if(size<.05)return null;
    const near=(tip,k,limit)=>face[k] && Math.hypot(h[tip].x-face[k].x,h[tip].y-face[k].y)<limit*size;
    const [i,m,r,p]=[8,12,16,20].map(t=>fingerExtended(h,t,t-2,t-3));
    const palm=Math.max(.04,dist3(h[0],h[9]));
    if(i&&m&&r&&p && dist3(h[8],h[20])>palm*.9){
      if(near(4,152,.22))return 'MOTHER';
      if(near(4,10,.24))return 'FATHER';
    }
    if(i&&m&&r&&!p && near(8,152,.24))return 'WATER';
    if(i&&!m&&!r&&!p && near(8,10,.33))return 'THINK';
    if(near(8,13,.16) && [4,12,16,20].every(t=>dist3(h[8],h[t])<palm*.42))return 'EAT';
    return null;
  }

  function classifyHeuristicASL(domHand, secHand, bodyZone) {
    const candidates = [];
    if (!domHand) return candidates;

    const wrist = domHand[0];
    const palmScale = Math.max(0.04, dist3(wrist, domHand[9]));
    const thumbOut = dist3(domHand[4], domHand[5]) / palmScale > 0.65;
    const indexUp = fingerExtended(domHand, 8, 6, 5);
    const middleUp = fingerExtended(domHand, 12, 10, 9);
    const ringUp = fingerExtended(domHand, 16, 14, 13);
    const pinkyUp = fingerExtended(domHand, 20, 18, 17);
    const pinchThumbIndex = dist3(domHand[4], domHand[8]) / palmScale < 0.34;
    const indexMiddleSpread = dist3(domHand[8], domHand[12]) / palmScale;

    // 1. Two-Hand Relational Signs (run in parallel with 1-hand signs)
    if (secHand) {
      const handsDist = dist3(domHand[0], secHand[0]) / palmScale;
      const tipsDist = dist3(domHand[8], secHand[8]) / palmScale;
      if (tipsDist < 0.55 && !indexUp && !middleUp) {
        candidates.push({ label: "MORE", score: 0.93, type: "SIGN", source: "2-Hand Holistic" });
      }
      if (handsDist < 1.15 && !indexUp && !middleUp && !ringUp && !pinkyUp) {
        candidates.push({ label: "WORK", score: 0.91, type: "SIGN", source: "2-Hand Holistic" });
      }
      if (handsDist < 1.1 && indexUp && middleUp && ringUp && pinkyUp) {
        candidates.push({ label: "HELP", score: 0.90, type: "SIGN", source: "2-Hand Holistic" });
      }
      if (indexUp && !middleUp && !ringUp && !pinkyUp && tipsDist < 0.45) {
        candidates.push({ label: "MEET", score: 0.90, type: "SIGN", source: "2-Hand Holistic" });
      }
    }

    // 2. Body-Anchored & Dynamic Single-Hand Signs
    if (indexUp && middleUp && ringUp && pinkyUp) {
      if (bodyZone === "Chin") {
        candidates.push({ label: "THANK YOU", score: 0.92, type: "SIGN", source: "Chin + Open Hand" });
      } else if (bodyZone === "Forehead") {
        candidates.push({ label: "HELLO", score: 0.91, type: "SIGN", source: "Forehead Salute" });
      } else if (bodyZone === "Chest") {
        candidates.push({ label: "PLEASE", score: 0.89, type: "SIGN", source: "Chest Zone" });
      } else {
        candidates.push({ label: "5", score: 0.90, type: "NUMBER", source: "Holistic Rules" });
        candidates.push({ label: "B", score: 0.84, type: "LETTER", source: "Holistic Rules" });
      }
    }

    // I LOVE YOU (Thumb + Index + Pinky)
    if (thumbOut && indexUp && !middleUp && !ringUp && pinkyUp) {
      candidates.push({ label: "I LOVE YOU", score: 0.95, type: "SIGN", source: "Holistic Rules" });
    }

    // Y vs 6
    if (thumbOut && !indexUp && !middleUp && !ringUp && pinkyUp) {
      candidates.push({ label: "Y", score: 0.91, type: "LETTER", source: "Holistic Rules" });
    }

    // L
    if (thumbOut && indexUp && !middleUp && !ringUp && !pinkyUp) {
      candidates.push({ label: "L", score: 0.92, type: "LETTER", source: "Holistic Rules" });
    }

    // 1 vs D vs Z (trajectory check on pinky/index)
    if (!thumbOut && indexUp && !middleUp && !ringUp && !pinkyUp) {
      const zMotion = detectZTrajectory(state.indexTrail);
      if (zMotion) {
        candidates.push({ label: "Z", score: 0.92, type: "LETTER", source: "Motion Trajectory" });
      } else {
        candidates.push({ label: "D", score: 0.89, type: "LETTER", source: "Holistic Rules" });
        candidates.push({ label: "1", score: 0.88, type: "NUMBER", source: "Holistic Rules" });
      }
    }

    // V vs 2 vs U vs R
    if (!thumbOut && indexUp && middleUp && !ringUp && !pinkyUp) {
      if (indexMiddleSpread > 0.36) {
        candidates.push({ label: "V", score: 0.90, type: "LETTER", source: "Holistic Rules" });
        candidates.push({ label: "2", score: 0.89, type: "NUMBER", source: "Holistic Rules" });
      } else {
        candidates.push({ label: "U", score: 0.89, type: "LETTER", source: "Holistic Rules" });
      }
    }

    // W vs 6
    if (!thumbOut && indexUp && middleUp && ringUp && !pinkyUp) {
      candidates.push({ label: "W", score: 0.90, type: "LETTER", source: "Holistic Rules" });
      candidates.push({ label: "6", score: 0.88, type: "NUMBER", source: "Holistic Rules" });
    }

    // F vs OK vs 9
    if (pinchThumbIndex && middleUp && ringUp && pinkyUp) {
      candidates.push({ label: "F", score: 0.91, type: "LETTER", source: "Holistic Rules" });
      candidates.push({ label: "OK", score: 0.89, type: "SIGN", source: "Holistic Rules" });
      candidates.push({ label: "9", score: 0.87, type: "NUMBER", source: "Holistic Rules" });
    }

    // I vs J
    if (!thumbOut && !indexUp && !middleUp && !ringUp && pinkyUp) {
      const jMotion = detectJTrajectory(state.pinkyTrail);
      if (jMotion) {
        candidates.push({ label: "J", score: 0.92, type: "LETTER", source: "Motion Trajectory" });
      } else {
        candidates.push({ label: "I", score: 0.91, type: "LETTER", source: "Holistic Rules" });
      }
    }

    // A / S / YES (Closed fist)
    if (!indexUp && !middleUp && !ringUp && !pinkyUp && !pinchThumbIndex) {
      if (state.nmm.headNod) {
        candidates.push({ label: "YES", score: 0.93, type: "SIGN", source: "Fist + Head Nod" });
      } else if (thumbOut) {
        candidates.push({ label: "A", score: 0.90, type: "LETTER", source: "Holistic Rules" });
      } else {
        candidates.push({ label: "S", score: 0.89, type: "LETTER", source: "Holistic Rules" });
      }
    }

    // O / 0
    if (pinchThumbIndex && !middleUp && !ringUp && !pinkyUp) {
      candidates.push({ label: "O", score: 0.89, type: "LETTER", source: "Holistic Rules" });
      candidates.push({ label: "0", score: 0.87, type: "NUMBER", source: "Holistic Rules" });
    }

    return candidates;
  }

  function detectJTrajectory(trail) {
    if (trail.length < 3 || trail.at(-1).ms-trail[0].ms<220) return false;
    const first = trail[0];
    const mid = trail.find(p=>p.ms>=(first.ms+trail.at(-1).ms)/2);
    const last = trail[trail.length - 1];
    return (mid.y - first.y > .45*mid.scale) && (Math.abs(last.x - mid.x) > .35*mid.scale);
  }

  function detectZTrajectory(trail) {
    let delta=0;
    if (trail.length < 4 || trail.at(-1).ms-trail[0].ms<240) return false;
    let dxSignChanges = 0;
    let prevDx = 0;
    for (let i = 1; i < trail.length; i++) {
      delta+=(trail[i].x-trail[i-1].x)/trail[i].scale;
      if(Math.abs(delta)<.14)continue;
      const s=Math.sign(delta);
      delta=0;
      if (prevDx !== 0 && s !== prevDx) dxSignChanges++;
      prevDx = s;
    }
    return dxSignChanges >= 2;
  }

  // Banded Dynamic Time Warping (DTW) across 24x64 sequences
  let prior=new Float32Array(SEQ_LEN+1), current=new Float32Array(SEQ_LEN+1);
  function computeSequenceDTW(seqA, seqB) {
    const band = 4;
    const INF = 1e9;
    prior.fill(INF);
    prior[0]=0;
    for(let i=1;i<=SEQ_LEN;i++){
      current.fill(INF);
      const jStart = Math.max(1, i - band);
      const jEnd = Math.min(SEQ_LEN, i + band);
      for (let j = jStart; j <= jEnd; j++) {
        let frameDist = 0;
        const offA = (i - 1) * FEAT_DIM;
        const offB = (j - 1) * FEAT_DIM;
        for (let k = 0; k < FEAT_DIM; k++) {
          const d = seqA[offA + k] - seqB[offB + k];
          frameDist += d * d;
        }
        frameDist = Math.sqrt(frameDist / FEAT_DIM);
        current[j]=frameDist+Math.min(prior[j],current[j-1],prior[j-1]);
      }
      const swap=prior;
      prior=current;
      current=swap;
    }
    return prior[SEQ_LEN]/SEQ_LEN;
  }

  function flattenFrameBuffer(frames) {
    const flat = new Float32Array(SEQ_LEN * FEAT_DIM);
    for (let i = 0; i < SEQ_LEN; i++) {
      const srcIdx = Math.min(frames.length - 1, Math.floor((i / SEQ_LEN) * frames.length));
      flat.set(frames[srcIdx], i * FEAT_DIM);
    }
    return flat;
  }

  async function classifyWithModelsAndRules(holisticOut) {
    const dims=state.onnxShape;
    const ctc=isCTC(dims[2]) && state.recognitionMode==='LETTERS' && state.onnxSession;
    let candidates=classifyHeuristicASL(holisticOut.domHand,holisticOut.secHand,holisticOut.bodyZone);
    if(state.recognitionMode==='LETTERS' && !ctc){
      const label=alphabetProposal(holisticOut.domHand,state.indexTrail,state.pinkyTrail);
      candidates=label?[{label,type:'LETTER',score:'EMNTR'.includes(label) ? .79 : .89,source:'Experimental A–Z'}]:[];
    } else if(state.recognitionMode==='AUTO'){
      const label=anchoredWord(holisticOut.domHand,holisticOut.face);
      if(label)candidates=[{label,type:'SIGN',score:.78,source:'Review · face location'}];
    }
    if(state.recognitionMode==='PERSONAL')candidates=[];
    const flatSeq=resampleSequence(state.frameBuffer);
    if(flatSeq && !ctc){
      const dtwMatches=await templateMatches(flatSeq,state.customSigns);
      candidates=candidates.concat(dtwMatches);

      // 2. Trained TensorFlow.js 1D-CNN
      if (state.tfModel && state.tfLabels.length >= 2 && typeof tf !== "undefined") {
        try {
          const probs = tf.tidy(() => {
            const input = tf.tensor3d(flatSeq, [1, SEQ_LEN, FEAT_DIM]);
            return state.tfModel.predict(input).dataSync();
          });
          const calibrated=distribution(Array.from(probs),state.temperature);
          if(!uncertain(calibrated))for (let i = 0; i < state.tfLabels.length; i++) {
            candidates.push({
              label: state.tfLabels[i],
              score: calibrated[i],
              type: "SIGN",
              source: "TF.js 1D-CNN"
            });
          }
        } catch (err) {
          console.warn("TF.js inference skip:", err);
        }
      }

    }
    const active=activePose(holisticOut,state.frameBuffer);
    const session=state.onnxSession,labels=state.onnxLabels;
    if(state.recognitionMode!=='PERSONAL' && session && (ctc||!isCTC(dims[2]))){
      const [_,steps,width]=dims;
      const frames=width===161?state.v6Buffer:state.frameBuffer;
      const field=width===161?'f':ctc?'hand':'feat';
      let data=resampleSequence(frames,steps,ctc?63:width,field);
      if(data && width===129)data=handFeatures129(data);
      const ready=!!data;
      // Keep the legacy early inference cadence but discard padded predictions.
      if(!ready&&!ctc&&frames.length>=(width===161?steps:12))
        data=resampleSequence(frames,steps,width,field,true);
      if(data){
        const tensor=new ort.Tensor('float32',data,dims);
        const run=()=>session.run({[session.inputNames[0]]:tensor});
        const outputs=await (session.worker?run():exclusive(run));
        if(session!==state.onnxSession || labels!==state.onnxLabels)return null;
        const out=outputs[session.outputNames[0]];
        if(ctc)return active&&labels.length?decodeCTC(out,labels,state.lexicon):null;
        if(ready && labels.length===out.data.length){
          const logits=Array.from(out.data);
          const max=Math.max(...logits);
          const probs=distribution(logits.map(x=>Math.exp(x-max)));
          if(uncertain(probs))return null;
          probs.forEach((score,i)=>{
            const label=labels[i];
            const type=/^[A-Z]$/.test(label)?'LETTER':/^\d+$/.test(label)?'NUMBER':'SIGN';
            candidates.push({label,score,type,source:'ONNX Model'});
          });
        }
      }
    }
    if(ctc||!active)return null;

    // Apply Mode Filter & Context Disambiguation (Fix for V/2, W/6, F/OK)
    candidates = candidates.filter((c) => {
      if (state.recognitionMode === "LETTERS") return c.type === "LETTER";
      if (state.recognitionMode === "NUMBERS") return c.type === "NUMBER";
      return true;
    });

    // Context boost in Auto Mode
    candidates.forEach((c) => {
      if (state.lastCommittedType === "NUMBER" && c.type === "NUMBER") c.score += 0.04;
      if (state.lastCommittedType === "LETTER" && c.type === "LETTER") c.score += 0.03;
    });

    // Deduplicate by label keeping highest score
    const bestByLabel = new Map();
    for (const c of candidates) {
      const existing = bestByLabel.get(c.label);
      if (!existing || c.score > existing.score) {
        bestByLabel.set(c.label, c);
      }
    }

    const sorted = Array.from(bestByLabel.values()).sort((a, b) => b.score - a.score);
    if (!sorted.length) return null;

    const top = sorted[0];
    const runnerUpScore = sorted[1] ? sorted[1].score : 0.45;
    const margin=top.score-(sorted[1]?.score??0);
    // Do not treat unrelated matcher scores as probabilities. Apply a conservative
    // ambiguity check to the three strongest distinct labels.
    const strengths=sorted.slice(0,3).map(c=>c.score);
    if(top.score<.75 || margin<.15 || uncertain(distribution(strengths,.12)))return null;
    const uncertainFlags=[];
    if(top.type==='NUMBER'||/^\d+$/.test(top.label))uncertainFlags.push('NUMBER');
    if(state.nmm.headShake)uncertainFlags.push('NEGATION');
    if(margin<.22)uncertainFlags.push('CLOSE_ALTERNATIVE');
    const marginBonus = Math.min(0.10, Math.max(0, (top.score - runnerUpScore) * 0.5));
    const calibratedConf = Math.max(0, Math.min(0.99, top.score * 0.92 + marginBonus));

    return {
      label: top.label,
      type: top.type,
      source: top.source,
      confidence: calibratedConf,
      margin, uncertainFlags, top3:sorted.slice(0,3).map(({label,score,source})=>({label,score,source})),
      runnerUp: sorted[1] ? sorted[1].label : null
    };
  }

  // ==========================================================================
  return {alphabetProposal,anchoredWord,detectJTrajectory,detectZTrajectory,computeSequenceDTW,track,extractHolisticFeatureVector,classifyWithModelsAndRules,flattenFrameBuffer};
  }
  const {alphabetProposal,computeSequenceDTW,track,extractHolisticFeatureVector,classifyWithModelsAndRules,flattenFrameBuffer}=makeEngine(state);
  // 5. Release-Locked Finite State Machine & Frame Pipeline
  // ==========================================================================
  function setFsmState(next) {
    state.fsmState = next;
    el.fsmStateText.textContent = next;
    el.fsmDot.className = "fsm-indicator";
    if (next === "DETECTING") el.fsmDot.classList.add("detecting");
    if (next === "COMMITTED") el.fsmDot.classList.add("committed");
    if (next === "WAIT_FOR_RELEASE") el.fsmDot.classList.add("locked");
  }

  async function onHolisticResults(results,frame) {
    const canvas = el.overlayCanvas;
    const ctx = canvas.getContext("2d");
    if (el.webcam.videoWidth && canvas.width !== el.webcam.videoWidth) {
      canvas.width = el.webcam.videoWidth;
      canvas.height = el.webcam.videoHeight;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const now=performance.now();
    const holisticOut=track(results,now);
    drawHolisticSkeleton(ctx, canvas.width, canvas.height, results);

    // Update NMM & Zone HUD
    el.bodyZoneText.textContent = holisticOut.bodyZone;
    el.nmmHands.textContent = `Hands: ${holisticOut.handCount}`;
    el.nmmHands.classList.toggle("active", holisticOut.handCount > 0);

    const browText = state.nmm.browRaise ? "Raised" : state.nmm.browFurrow ? "Furrowed" : "Neutral";
    el.nmmBrowRaise.textContent = `Eyebrows: ${browText}`;
    el.nmmBrowRaise.classList.toggle("active", state.nmm.browRaise || state.nmm.browFurrow);

    const headText = state.nmm.headShake ? "Shaking" : state.nmm.headNod ? "Nodding" : "Neutral";
    el.nmmHead.textContent = `Head: ${headText}`;
    el.nmmHead.classList.toggle("active", state.nmm.headShake || state.nmm.headNod);

    const detected=cuesOf(state.nmm);
    ui('faceCues').textContent=state.nmm.faceVisible?(detected.map(k=>cueNames[k]).join(' · ')||'Face tracked'):'Face out of view';
    coachFrame(holisticOut);
    if(glossReady && (state.nmm.samples||state.nmm.eyeBase))
      ui('calibration').textContent=state.nmm.samples?'Relax your face · '+state.nmm.samples.length+' / 12 frames':'Neutral face set for this camera session';
    if(holisticOut.occluded){state.neutralSince=null;return;}
    // Custom Multi-Take Recording Capture
    if (state.isRecordingTake) {
      if(!holisticOut.handCount){
        if(state.recordedFrames.length && now-state.recordedFrames.at(-1).ms>150){
          state.recordedFrames=[];
          el.recordFrameCount.textContent='0 / 24';
          el.recordProgressBar.style.width='0%';
        }
        return;
      }
      const frames=state.recordedFrames;
      if(frames.length && (now-frames.at(-1).ms>150 || now<frames.at(-1).ms))frames.length=0;
      frames.push({ms:now,feat:holisticOut.feat});
      const count=Math.min(24,1+Math.floor((now-frames[0].ms)/50));
      el.recordFrameCount.textContent=count+' / 24';
      el.recordProgressBar.style.width=count/24*100+'%';
      if(count===24)await finishRecordingTake();
      return;
    }



    // No hands visible -> reset lock and handle auto-pause spacing/punctuation
    if (!holisticOut.handCount) {
      state.neutralSince=null;
      state.missingSince ??= now;
      if(now-state.missingSince<=HAND_DROP_GRACE_MS)return;
      ui('ranking').textContent='';
      state.candidateStartTime=0;
      state.lockedLabel = null;
      state.candidateLabel = null;
      el.holdProgressBar.style.width = "0%";
      el.liveSignLabel.textContent = "—";
      el.liveSignSource.textContent = "No hands in frame";
      el.liveConfidenceText.textContent = "Ranking score: 0%";

      if (state.fsmState !== "IDLE") setFsmState("IDLE");

      const pauseElapsed = now - state.lastHandSeenTime;
      if (state.lastHandSeenTime > 0 && state.glossTokens.length > 0) {
        if (pauseElapsed > 1300 && !state.autoSpaceInserted) {
          insertWordBoundary();
          state.autoSpaceInserted = true;
          el.pauseTimerText.textContent = "Word space inserted";
        } else if (pauseElapsed > 3200 && !state.autoPeriodInserted) {
          appendGlossToken(".");
          state.autoPeriodInserted = true;
          el.pauseTimerText.textContent = "Sentence ended";
        }
      }
      return;
    }

    if(state.missingSince!=null && now-state.missingSince>HAND_DROP_GRACE_MS){
      state.lockedLabel=state.candidateLabel=null;
      state.candidateStartTime=0;
      setFsmState('IDLE');
    }
    state.missingSince=null;
    // Hands present
    state.lastHandSeenTime = now;
    state.autoSpaceInserted = false;
    state.autoPeriodInserted = false;

    const generation=state.generation;
    let pred;
    try { pred=await classifyWithModelsAndRules(holisticOut); }
    catch(error){
      if(error?.message==='Superseded frame')return;
      console.warn('Inference skipped',error);
      if(generation===state.generation){state.candidateLabel=null;el.liveSignSource.textContent='Inference unavailable';}
      return;
    }
    if(generation!==state.generation || (frame && state.activeFrame!==frame))return;
    ui('ranking').textContent=pred ? [
      ...pred.top3.map(c=>c.label+' '+Math.round(c.score*100)),
      ...pred.uncertainFlags.map(f=>'Verify '+f.toLowerCase().replaceAll('_',' '))
    ].join(' · ') : '';
    if (!pred) {
      if(state.spelling)state.spelling.previous=[];
      state.candidateLabel=null;
      state.candidateStartTime=0;
      if(state.fsmState==='WAIT_FOR_RELEASE'){
        state.neutralSince ??= now;
        if(now-state.neutralSince>=NEUTRAL_RELEASE_MS){
          state.lockedLabel=state.neutralSince=null;
          setFsmState('IDLE');
        }
      } else setFsmState('IDLE');
      el.liveSignLabel.textContent="—";
      el.liveSignSource.textContent="Unknown · no clear match";
      el.liveConfidenceText.textContent="—";
      el.holdProgressBar.style.width="0%";
      return;
    }

    state.neutralSince=null;
    const confPct = Math.round(pred.confidence * 100);
    el.liveSignLabel.textContent = pred.label;
    el.liveSignSource.textContent = pred.source;
    el.liveConfidenceText.textContent = `Ranking score: ${confPct}%`;

    if(pred.spans && !state.practiceActive){
      const fresh=agreeLetters(state.spelling??={},pred.spans,now,state.onnxShape[1]*50);
      state.candidateLabel=null;
      state.candidateStartTime=0;
      setFsmState('DETECTING');
      el.holdProgressBar.style.width=fresh?'100%':'50%';
      for(const letter of fresh){
        if(letter===' ')insertWordBoundary();
        else handleRecognizedSign({...pred,label:letter});
      }
      return;
    }

    // Release-Lock Check: if same sign is still held after commit, stay locked until changed or dropped
    if (state.fsmState === "WAIT_FOR_RELEASE") {
      if (pred.label === state.lockedLabel) {
        el.holdProgressBar.style.width = "100%";
        return;
      } else {
        state.lockedLabel = null;
        setFsmState("IDLE");
      }
    }

    // Dwell Accumulation
    if (pred.label !== state.candidateLabel) {
      state.dwellCues=currentCues();
      state.candidateLabel = pred.label;
      state.candidateStartTime = now;
      setFsmState("DETECTING");
      el.holdProgressBar.style.width = "10%";
      return;
    }

    state.dwellCues=mergeCues(state.dwellCues||[],currentCues());
    pred.cues=state.dwellCues;
    const heldMs = now - state.candidateStartTime;
    const progress = Math.min(100, (heldMs / state.dwellMs) * 100);
    el.holdProgressBar.style.width = `${progress}%`;

    if (heldMs >= state.dwellMs) {
      setFsmState("COMMITTED");
      handleRecognizedSign(pred);
      state.lockedLabel = pred.label;
      setFsmState("WAIT_FOR_RELEASE");
    }
  }

  function drawHolisticSkeleton(ctx, w, h, results) {
    const drawPts = (landmarks, color, radius = 3.5) => {
      if (!landmarks) return;
      ctx.fillStyle = color;
      for (const lm of landmarks) {
        ctx.beginPath();
        ctx.arc(lm.x * w, lm.y * h, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    };
    const drawLines = (landmarks, pairs, color) => {
      if (!landmarks) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      for (const [a, b] of pairs) {
        if (!landmarks[a] || !landmarks[b]) continue;
        ctx.beginPath();
        ctx.moveTo(landmarks[a].x * w, landmarks[a].y * h);
        ctx.lineTo(landmarks[b].x * w, landmarks[b].y * h);
        ctx.stroke();
      }
    };

    const handConns = [
      [0,1],[1,2],[2,3],[3,4],
      [0,5],[5,6],[6,7],[7,8],
      [5,9],[9,10],[10,11],[11,12],
      [9,13],[13,14],[14,15],[15,16],
      [13,17],[17,18],[18,19],[19,20],[0,17]
    ];

    if (results.poseLandmarks) {
      drawLines(results.poseLandmarks, [[11,12],[11,13],[13,15],[12,14],[14,16]], "rgba(148,163,184,0.5)");
    }
    if (results.rightHandLandmarks) {
      drawLines(results.rightHandLandmarks, handConns, "rgba(56,189,248,0.75)");
      drawPts(results.rightHandLandmarks, "#38bdf8", 3.5);
    }
    if (results.leftHandLandmarks) {
      drawLines(results.leftHandLandmarks, handConns, "rgba(168,85,247,0.75)");
      drawPts(results.leftHandLandmarks, "#c084fc", 3.5);
    }
  }

  // ==========================================================================
  // 6. Commit Logic, Uncertain Queue, Auto-Fix & Gloss-to-English Translator
  // ==========================================================================
  function handleRecognizedSign(pred) {
    // If Practice Test is active, route directly to blind grader
    if (state.practiceActive) {
      gradePracticeAttempt(pred.label);
      return;
    }

    // Route low-ranking score signs to Uncertain Approval Queue instead of polluting transcript
    if (pred.confidence < state.confGate) {
      addReviewChip({
        kind: "uncertain",
        label: pred.label,
        alt: pred.runnerUp,
        confidence: pred.confidence, cues:pred.cues||currentCues(),
        type: pred.type
      });
      showToast(`Low confidence (${Math.round(pred.confidence * 100)}%) — queued for approval`);
      return;
    }

    commitSignToken(pred.label, pred.type,pred.cues);
  }

  function commitSignToken(label, type = "SIGN",cues=currentCues()) {
    pushUndoSnapshot();

    const decorated = label;
    // Merge consecutive fingerspelled letters into a word token
    if ((type === "LETTER" || type === "NUMBER") &&
        state.glossTokens.length > 0 &&
        state.glossTokens[state.glossTokens.length - 1].isSpelled) {
      const last=state.glossTokens.at(-1);
      last.cues=mergeCues(last.cues||[],cues);
      last.text+=label;
    } else {
      state.glossTokens.push({
        text: decorated, cues,
        isSpelled: type === "LETTER" || type === "NUMBER"
      });
    }

    state.lastCommittedType = type;
    renderTranscripts();
  }

  function insertWordBoundary() {
    if (!state.glossTokens.length) return;
    const last = state.glossTokens[state.glossTokens.length - 1];
    if (last.isSpelled) {
      last.isSpelled = false;
      checkFingerspelledAutoFix(last.text);
    }
  }

  function appendGlossToken(punct) {
    pushUndoSnapshot();
    insertWordBoundary();
    state.glossTokens.push({ text: punct, isSpelled: false });
    renderTranscripts();
  }

  function checkFingerspelledAutoFix(word) {
    const clean = word.toUpperCase();
    if (clean.length < 3 || state.customDictionary.has(clean) || BASE_DICTIONARY.includes(clean)) return;

    // Find closest dictionary word within Levenshtein distance <= 2
    let bestWord = null;
    let bestDist = 3;
    for (const dictWord of BASE_DICTIONARY) {
      if (Math.abs(dictWord.length - clean.length) > 2) continue;
      const d = levenshtein(clean, dictWord);
      if (d < bestDist) {
        bestDist = d;
        bestWord = dictWord;
      }
    }
    if (bestWord) {
      addReviewChip({
        kind: "fix",
        original: clean,
        suggestion: bestWord
      });
    }
  }

  function levenshtein(a, b) {
    const dp = Array.from({ length: a.length + 1 }, (_, i) => [i]);
    for (let j = 1; j <= b.length; j++) dp[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      for (let j = 1; j <= b.length; j++) {
        dp[i][j] = a[i - 1] === b[j - 1]
          ? dp[i - 1][j - 1]
          : 1 + Math.min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]);
      }
    }
    return dp[a.length][b.length];
  }

  function addReviewChip(item) {
    state.reviewQueue.push({ id: Date.now() + Math.random(), ...item });
    // Keep unreviewed items until approved or dismissed.
    renderReviewQueue();
  }

  function renderReviewQueue() {
    if (!state.reviewQueue.length) {
      el.queueChipsContainer.innerHTML = `<span class="muted-hint">Uncertain signs (&lt;${Math.round(state.confGate * 100)}% ranking score) and spelling fixes appear here for 1-tap approval.</span>`;
      return;
    }

    el.queueChipsContainer.innerHTML = state.reviewQueue.map((item) => {
      if (item.kind === "uncertain") {
        const pct = Math.round(item.confidence * 100);
        return `
          <div class="queue-chip" data-approve-id="${item.id}">
            <span>Approve: <strong>${escapeHtml(item.label)}</strong> (${pct}%)</span>
            <span class="queue-dismiss" data-dismiss-id="${item.id}" title="Dismiss">&times;</span>
          </div>
        `;
      } else {
        return `
          <div class="queue-chip fix-chip" data-fix-id="${item.id}">
            <span>Fix: ${escapeHtml(item.original)} &rarr; <strong>${escapeHtml(item.suggestion)}</strong></span>
            <span class="queue-dismiss" data-dismiss-id="${item.id}" title="Dismiss">&times;</span>
          </div>
        `;
      }
    }).join("");

    el.queueChipsContainer.querySelectorAll("[data-approve-id]").forEach((chip) => {
      chip.addEventListener("click", (e) => {
        if (e.target.hasAttribute("data-dismiss-id")) return;
        const id = Number(chip.getAttribute("data-approve-id"));
        const idx = state.reviewQueue.findIndex((x) => x.id === id);
        if (idx >= 0) {
          const item = state.reviewQueue.splice(idx, 1)[0];
          commitSignToken(item.label, item.type || "SIGN",item.cues);
          renderReviewQueue();
        }
      });
    });

    el.queueChipsContainer.querySelectorAll("[data-fix-id]").forEach((chip) => {
      chip.addEventListener("click", (e) => {
        if (e.target.hasAttribute("data-dismiss-id")) return;
        const id = Number(chip.getAttribute("data-fix-id"));
        const idx = state.reviewQueue.findIndex((x) => x.id === id);
        if (idx >= 0) {
          const item = state.reviewQueue.splice(idx, 1)[0];
          pushUndoSnapshot();
          for (let i = state.glossTokens.length - 1; i >= 0; i--) {
            if (state.glossTokens[i].text.toUpperCase() === item.original) {
              state.glossTokens[i].text = item.suggestion;
              break;
            }
          }
          renderTranscripts();
          renderReviewQueue();
          showToast(`Replaced ${item.original} with ${item.suggestion} (Undo available)`);
        }
      });
    });

    el.queueChipsContainer.querySelectorAll("[data-dismiss-id]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const id = Number(btn.getAttribute("data-dismiss-id"));
        state.reviewQueue = state.reviewQueue.filter((x) => x.id !== id);
        renderReviewQueue();
      });
    });
  }

  function pushUndoSnapshot() {
    state.undoStack.push(JSON.parse(JSON.stringify(state.glossTokens)));
    if (state.undoStack.length > 25) state.undoStack.shift();
    el.btnUndo.disabled = false;
  }

  function undoLastAction() {
    if (!state.undoStack.length) return;
    state.glossTokens = state.undoStack.pop();
    el.btnUndo.disabled = state.undoStack.length === 0;
    renderTranscripts();
    showToast("Reverted last change");
  }

  // Structural ASL Gloss -> Natural English Translator
  function translateGlossToEnglish(rawGloss) {
    const cleaned = rawGloss.trim();
    if (!cleaned) return "";

    const sentences = cleaned.split(/(?<=[.?!])\s+/);
    const out = sentences.map((sent) => {
      let isQuestion = sent.includes("[?]") || sent.endsWith("?");
      let isNegated = sent.includes("[NEG]");
      let text = sent.replace(/\[\?\]/g, "").replace(/\[NEG\]/g, "").replace(/[.?!]+$/, "").trim();
      if (!text) return "";

      const words = text.split(/\s+/);
      const timeWords = new Set(["TOMORROW", "TODAY", "YESTERDAY", "NOW", "LATER"]);
      let frontedTime = null;
      const filtered = [];

      for (const w of words) {
        const up = w.toUpperCase();
        if (timeWords.has(up) && !frontedTime) {
          frontedTime = up.toLowerCase();
        } else if (up === "NOT" || up === "NO") {
          isNegated = true;
        } else {
          filtered.push(up);
        }
      }

      // Common ASL Topic-Comment reorderings
      let phrase = filtered.join(" ").toLowerCase();
      phrase = phrase
        .replace(/\bthank you\b/g, "thank you")
        .replace(/\bi love you\b/g, "I love you")
        .replace(/\bwork i go\b/g, "I am going to work")
        .replace(/\bschool i go\b/g, "I am going to school")
        .replace(/\bhome i go\b/g, "I am going home")
        .replace(/\bname you what\b/g, "what is your name")
        .replace(/\byou help me\b/g, "can you help me");

      if (isNegated && !/\b(not|don't|no)\b/.test(phrase)) {
        phrase = phrase.startsWith("i ")
          ? phrase.replace(/^i /, "I do not ")
          : `not ${phrase}`;
      }

      if (frontedTime) {
        phrase = `${phrase} ${frontedTime}`;
      }

      phrase = phrase.replace(/\bi\b/g, "I");
      phrase = phrase.charAt(0).toUpperCase() + phrase.slice(1);
      return phrase + (isQuestion ? "?" : ".");
    });

    return out.filter(Boolean).join(" ");
  }

  function renderTranscripts() {
    const glossStr = state.glossTokens.map((t) => t.text).join(" ").replace(/\s+([.?])/g, "$1");
    el.glossOutput.textContent = glossStr;
    el.glossOutput.scrollTop=el.glossOutput.scrollHeight;
    renderCueTrack();
    const english = translateGlossToEnglish(glossStr);
    el.englishOutput.value = english;
    el.convBigCaption.textContent = english || "Waiting for signs...";
    el.convGlossSub.textContent = expressionText(state.glossTokens) || "—";
  }

  // ==========================================================================
  // 7. Multi-Take Motion Sequence Recording & Strict JSON Validation
  // ==========================================================================
  function validTrainingLabel(word){return LABEL_REGEX.test(word);}
  function startRecordingTake() {
    const raw = el.customSignInput.value.trim().toUpperCase();
    if (!validTrainingLabel(raw)) {
      showToast("Enter a sign label first (e.g., COFFEE)");
      el.customSignInput.focus();
      return;
    }
    if(!state.camRunning)return showToast("Start the camera to record a real example.");
    state.isRecordingTake = true;
    state.recordLabel = raw;
    state.recordedFrames = [];
    el.btnRecordTake.disabled = true;
    el.recordStatusText.textContent = `Recording "${raw}" — perform full sign movement now!`;
    el.recordFrameCount.textContent = `0 / ${SEQ_LEN}`;
    el.recordProgressBar.style.width = "0%";

  }

  async function finishRecordingTake() {
    state.isRecordingTake = false;
    el.btnRecordTake.disabled = false;
    const label = state.recordLabel;
    const flat=resampleSequence(state.recordedFrames);
    if(!flat)return showToast('Tracking gap. Please record again.');

    const existing = state.customSigns[label] || { label, takes: [], updatedAt: Date.now() };
    existing.takes.push(flat);
    existing.updatedAt = Date.now();
    await saveSignToDB(existing);

    el.recordStatusText.textContent = `Saved take #${existing.takes.length} for "${label}"`;
    el.recordFrameCount.textContent = `${SEQ_LEN} / ${SEQ_LEN}`;
    el.recordProgressBar.style.width = "100%";
    showToast(`Recorded motion take #${existing.takes.length} for "${label}"`);
  }

  function exportCustomSignsJson() {
    const payload = {
      schema: "asl-studio-motion-v4",
      exportedAt: new Date().toISOString(),
      signs: Object.values(state.customSigns).map((item) => ({
        label: item.label,
        takes: item.takes.map((arr) => Array.from(arr))
      }))
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "asl_motion_library_v4.json";
    a.click();
    URL.revokeObjectURL(url);
    showToast("Exported validated v4 motion JSON");
  }

  async function importCustomSignsJson(file) {
    try {
      const text = await file.text();
      const data = JSON.parse(text);

      // Strict v4 Schema & Numeric Bounds Validation (Fix #6)
      if (!data || data.schema !== "asl-studio-motion-v4" || !Array.isArray(data.signs)) {
        throw new Error("Invalid schema: expected asl-studio-motion-v4");
      }
      let importedCount = 0;
      for (const entry of data.signs) {
        if (!entry || typeof entry.label !== "string" || !LABEL_REGEX.test(entry.label)) {
          continue;
        }
        if (!Array.isArray(entry.takes) || entry.takes.length === 0) continue;

        const validTakes = [];
        for (const take of entry.takes) {
          if (!Array.isArray(take) || take.length !== SEQ_LEN * FEAT_DIM) continue;
          const allFinite = take.every((n) => typeof n === "number" && Number.isFinite(n) && Math.abs(n) <= 50);
          if (allFinite) validTakes.push(new Float32Array(take));
        }
        if (validTakes.length > 0) {
          await saveSignToDB({
            label: entry.label,
            takes: validTakes,
            updatedAt: Date.now()
          });
          importedCount++;
        }
      }
      if (importedCount === 0) {
        throw new Error("No valid 24x64 finite motion sequences found in file.");
      }
      showToast(`Imported ${importedCount} validated sign(s)`);
    } catch (err) {
      showToast(`Import rejected: ${err.message}`);
    }
  }

  // ==========================================================================
  // 8. Blind Practice Test & Confusion Matrix (Fix #2: Validated Accuracy)
  // ==========================================================================
  function getPracticePool() {
    if(state.recognitionMode==='LETTERS')return [...LETTERS];
    if(state.recognitionMode==='PERSONAL')return [...new Set([...Object.keys(state.customSigns),...state.tfLabels])];
    const builtIn = ["MOTHER","FATHER","THINK","WATER","EAT","HELLO" , "THANK YOU", "YES", "I LOVE YOU", "MORE", "WORK", "HELP", "L", "V", "Y"];
    const custom = Object.keys(state.customSigns);
    return Array.from(new Set([...builtIn, ...custom]));
  }

  function nextPracticePrompt() {
    const pool = getPracticePool();
    if(!pool.length){
      state.practiceActive=false;
      el.practiceFeedback.textContent='Record a sign in Motion Trainer first.';
      return;
    }
    state.practiceTarget = pool[Math.floor(Math.random() * pool.length)];
    el.practiceTargetWord.textContent = state.practiceTarget;
    el.practiceFeedback.textContent = "Sign this word to the camera (or click Simulate Match / Mark Missed).";
  }

  function startPracticeDrill() {
    if(!getPracticePool().length)return showToast('Record a sign in Motion Trainer first.');
    state.practiceActive = true;
    el.btnSimPracticeHit.disabled = false;
    el.btnSkipPractice.disabled = false;
    nextPracticePrompt();
    showToast("Blind Practice Test started");
  }

  function gradePracticeAttempt(predictedLabel) {
    if (!state.practiceActive || !state.practiceTarget) return;
    const target = state.practiceTarget;
    const passed = predictedLabel === target;

    state.practiceStats.total++;
    if (passed) state.practiceStats.passed++;

    const key = `${target} -> ${predictedLabel}`;
    state.practiceStats.matrix[key] = (state.practiceStats.matrix[key] || 0) + 1;

    const rate = Math.round((state.practiceStats.passed / state.practiceStats.total) * 100);
    el.statPassed.textContent = String(state.practiceStats.passed);
    el.statTotal.textContent = String(state.practiceStats.total);
    el.statRate.textContent = `${rate}%`;
    el.validatedAccuracyBadge.innerHTML = `Measured Accuracy: <strong>${rate}% (${state.practiceStats.passed}/${state.practiceStats.total})</strong>`;

    renderConfusionMatrix();
    showToast(passed ? `Matched "${target}"!` : `Heard "${predictedLabel}" instead of "${target}"`);
    nextPracticePrompt();
  }

  function renderConfusionMatrix() {
    const entries = Object.entries(state.practiceStats.matrix).sort((a, b) => b[1] - a[1]);
    el.confusionMatrixContainer.innerHTML = entries.map(([pair, count]) => {
      const [t, p] = pair.split(" -> ");
      const isHit = t === p;
      return `
        <div class="cm-row">
          <span>Target: <strong>${escapeHtml(t)}</strong> &rarr; Recognized: <strong>${escapeHtml(p)}</strong></span>
          <span class="${isHit ? "cm-pass" : "cm-fail"}">${isHit ? "PASS" : "CONFUSED"} (&times;${count})</span>
        </div>
      `;
    }).join("");
  }

  // ==========================================================================
  // 9. On-Device TensorFlow.js 1D-CNN Trainer & ONNX Loader
  // ==========================================================================
  const PERSONAL='indexeddb://asl-personal-v1';

  function splitTakes(library,labels){
    const train=[],validation=[],calibration=[];
    const canCalibrate=labels.every(label=>library[label].takes.length>=3);
    labels.forEach((label,y)=>{
      const takes=library[label].takes;
      if(takes.length<2)throw Error('Record at least two takes per sign.');
      const held=Math.max(1,Math.floor(takes.length/5));
      takes.forEach((x,i)=>{
        if(x.length!==1536||!x.every(Number.isFinite))throw Error('Invalid training sequence');
        if(i>=takes.length-held)validation.push({x,y});
        else if(canCalibrate && i===takes.length-held-1)calibration.push({x,y});
        else {
          train.push({x,y});
          // Small in-plane rotation. Leave masks and face indicators unchanged.
          const aug=Float32Array.from(x);
          const angle=(i%2?1:-1)*.045;
          for(let j=0;j<aug.length;j+=64)for(let k=j;k<j+54;k+=3){
            aug[k]=x[k]*Math.cos(angle)-x[k+1]*Math.sin(angle);
            aug[k+1]=x[k]*Math.sin(angle)+x[k+1]*Math.cos(angle);
          }
          train.push({x:aug,y});
        }
      });
    });
    return {train,validation,calibration};
  }

  function fitTemperature(rows){
    let best=1,loss=Infinity;
    for(const t of [1,.5,.75,1.25,1.5,2,3,4]){
      const nll=rows.reduce((sum,{p,y})=>sum-Math.log(distribution(p,t)[y]),0);
      if(nll<loss){loss=nll;best=t;}
    }
    return best;
  }

  function metrics(rows,labels){
    const classes=labels.map((label,i)=>{
      const predicted=rows.filter(r=>r.pred===i);
      const actual=rows.filter(r=>r.y===i);
      const hits=predicted.filter(r=>r.y===i).length;
      const precision=hits/(predicted.length||1),recall=hits/(actual.length||1);
      return {label,precision,recall,f1:2*precision*recall/(precision+recall||1)};
    });
    return {classes,n:rows.length,macro:classes.reduce((v,c)=>v+c.f1,0)/classes.length};
  }

  function showMetrics({report,calibrated}){
    const pct=v=>(100*v).toFixed(1)+'%';
    ui('validation').textContent=[
      'Held-out Macro-F1 '+pct(report.macro)+' · '+report.n+' takes',
      calibrated?'Temperature fitted on separate takes':'Uncalibrated · record 3+ takes per sign',
      ...report.classes.map(c=>c.label+' · precision '+pct(c.precision)+' · recall '+pct(c.recall)+' · F1 '+pct(c.f1))
    ].join('\n');
  }

  async function savePersonal(model,metadata){
    model.setUserDefinedMetadata(metadata);
    await model.save(PERSONAL);
  }

  function activatePersonal(model,metadata){
    const {labels,temperature}=metadata;
    if(metadata.version!==1 || labels.length!==model.outputs[0].shape.at(-1) ||
       model.inputs[0].shape.slice(1).join()!=='24,64'||!(temperature>0))throw Error('Incompatible saved model');
    showMetrics(metadata);
    state.tfModel?.dispose();
    Object.assign(state,{tfModel:model,tfLabels:labels,temperature});
    el.tfjsModelStatus.textContent='Active · '+labels.length+' signs';
  }

  async function restorePersonal(){
    if(typeof tf==='undefined')return;
    let model;
    try {
      if(!(await tf.io.listModels())[PERSONAL])return;
      model=await tf.loadLayersModel(PERSONAL);
      if(state.tfModel){model.dispose();return;}
      activatePersonal(model,model.getUserDefinedMetadata());
    } catch(error){
      model?.dispose();
      el.tfjsTrainLog.textContent='Could not restore personal model. '+error.message;
    }
  }

  function evaluate(model,rows){
    return rows.map(({x,y})=>{
      const p=tf.tidy(()=>Array.from(model.predict(tf.tensor3d(Float32Array.from(x),[1,24,64])).dataSync()));
      if(!p.every(Number.isFinite))throw Error('Invalid validation score');
      return {p,y,pred:p.indexOf(Math.max(...p))};
    });
  }

  function accuracyText(logs){
    const acc=logs.acc ?? logs.accuracy;
    return Number.isFinite(acc)?Math.round(acc*100)+'%':'unavailable';
  }

  async function trainTfjsModel() {
    const labels = Object.keys(state.customSigns);
    if (labels.length < 2) {
      showToast("Record takes for at least 2 different signs first.");
      return;
    }
    if (typeof tf === "undefined") {
      showToast("TensorFlow.js library not loaded.");
      return;
    }

    el.btnTrainTfjs.disabled = true;
    el.tfjsModelStatus.textContent = "Training...";
    el.tfjsTrainLog.textContent = "Building 1D-CNN sequence tensors...";

    let xTensor,yTensor,model;
    try {
      const {train,validation,calibration}=splitTakes(state.customSigns,labels);
      const flat=new Float32Array(train.length*1536);
      train.forEach(({x},i)=>flat.set(x,i*1536));
      xTensor=tf.tensor3d(flat,[train.length,24,64]);
      yTensor=tf.tidy(()=>tf.oneHot(tf.tensor1d(train.map(r=>r.y),'int32'),labels.length));
      model=tf.sequential();
      model.add(tf.layers.conv1d({
        inputShape: [SEQ_LEN, FEAT_DIM],
        filters: 32,
        kernelSize: 3,
        activation: "relu",
        padding: "same"
      }));
      model.add(tf.layers.globalAveragePooling1d());
      model.add(tf.layers.dense({ units: 32, activation: "relu" }));
      model.add(tf.layers.dense({ units: labels.length, activation: "softmax" }));

      model.compile({
        optimizer: tf.train.adam(0.005),
        loss: "categoricalCrossentropy",
        metrics: ["accuracy"]
      });

      await model.fit(xTensor, yTensor, {
        epochs: 28,
        shuffle: true,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            if ((epoch + 1) % 7 === 0) {
              el.tfjsTrainLog.textContent = `Epoch ${epoch + 1}/28 — loss: ${logs.loss.toFixed(3)}, training accuracy: ${accuracyText(logs)}`;
            }
          }
        }
      });

      const metadata={version:1,labels,temperature:fitTemperature(evaluate(model,calibration)),
        calibrated:calibration.length>0,report:metrics(evaluate(model,validation),labels)};
      await savePersonal(model,metadata);
      activatePersonal(model,metadata);
      showToast('Personal model saved on this device');
    } catch (err) {
      if(model && model!==state.tfModel)model.dispose();
      el.tfjsTrainLog.textContent = `Training error: ${err.message}`;
      el.tfjsModelStatus.textContent = "Error";
    } finally {
      xTensor?.dispose();
      yTensor?.dispose();
      el.btnTrainTfjs.disabled = false;
    }
  }

  function modelShape(schema,t){
    if(['63','129'].includes(schema)&&Number.isInteger(t)&&t>=4&&t<=256)return [1,t,Number(schema)];
    if(schema==='64')return [1,24,64];
    if(schema!=='161'||!Number.isInteger(t)||t<4||t>256)throw Error('Select 4–256 time steps');
    return [1,t,161];
  }

  let loadVersion=0;
  async function loadOnnxModelFile(file) {
    const version=++loadVersion;
    if (typeof ort === "undefined") {
      showToast("ONNX Runtime Web not available.");
      return;
    }
    try {
      const buf = await file.arrayBuffer();
      if (!window.crossOriginIsolated && ort.env?.wasm) ort.env.wasm.numThreads=1;
      const dims=modelShape(ui('schema').value,Number(ui('steps').value));
      const session=await openModel(buf);
      try {
        if(session.inputNames.length!==1 || session.outputNames.length!==1)throw Error('Expected one input and one output');
        const test=new ort.Tensor('float32',new Float32Array(dims[1]*dims[2]),dims);
        const out=(await exclusive(() => session.run({[session.inputNames[0]]:test})))[session.outputNames[0]];
        const ctc=isCTC(dims[2]);
        if(out.dims.length!==(ctc?3:2)||out.dims[0]!==1||out.dims.at(-1)<2||
           (ctc&&out.dims[1]<1)||!out.data.every(Number.isFinite))
          throw Error(ctc?'Expected [1,time,vocabulary]':'Expected [1,classes]');
        if(version!==loadVersion){await session.release?.();return;}
        state.onnxExpectedClasses=out.dims.at(-1);
      } catch(error){await session.release?.();throw error;}
      const old=state.onnxSession;
      state.spelling={};
      state.onnxSession=session;
      state.onnxShape=dims;
      el.onnxModelStatus.textContent = `Loaded: ${file.name} [${dims}]`;
      state.onnxLabels=[];
      state.candidateLabel=null;
      el.onnxModelStatus.textContent+=' · Supply '+state.onnxExpectedClasses+' labels';
      showToast(el.onnxModelStatus.textContent);
      await exclusive(() => old?.release?.());
    } catch (err) {
      if(version!==loadVersion)return;
      el.onnxModelStatus.textContent = `Load failed: ${err.message}`;
      showToast("Failed to load .onnx model");
    }
  }

  async function loadOnnxLabelsFile(file) {
    try {
      const target=state.onnxSession;
      const parsed = JSON.parse(await file.text());
      if(target!==state.onnxSession)throw Error('Model changed. Select labels again.');
      if (!Array.isArray(parsed) || !parsed.every((s) => typeof s === "string")) {
        throw new Error("Labels JSON must be an array of strings.");
      }
      if(state.onnxExpectedClasses && parsed.length!==state.onnxExpectedClasses)
        throw Error('Expected '+state.onnxExpectedClasses+' labels, received '+parsed.length);
      if(isCTC(state.onnxShape[2])){
        validateCTC([],parsed,0);
        if(parsed.slice(1).some(ch=>!ch.trim()&&ch!==' '))throw Error('Invalid CTC character');
      }
      if(new Set(parsed).size!==parsed.length || parsed.some(v=>!v.length && !isCTC(state.onnxShape[2])))
        throw Error('Use unique labels');
      state.spelling={};
      state.onnxLabels = parsed;
      el.onnxModelStatus.textContent=el.onnxModelStatus.textContent?.split(' · Supply')[0]??'';
      showToast(`Loaded ${parsed.length} ONNX class labels`);
    } catch (err) {
      showToast(`Labels error: ${err.message}`);
    }
  }

  // ==========================================================================
  // 10. Speech Synthesis & Web Speech API Partner Microphone
  // ==========================================================================
  let localVoice;
  function warmVoices(){
    localVoice=window.speechSynthesis.getVoices().find(v=>v.localService && /^en/i.test(v.lang));
    return localVoice;
  }
  if(window.speechSynthesis){
    warmVoices();
    window.speechSynthesis.onvoiceschanged=warmVoices;
  }
  function speakText(text) {
    const clean = (text || "").trim();
    if (!clean) {
      showToast("Nothing to speak yet");
      return;
    }
    if (!("speechSynthesis" in window)) {
      showToast("Speech synthesis not supported in this browser");
      return;
    }
    const voice=localVoice || warmVoices();
    if(!voice)return showToast('Local English voice unavailable. Use the text display.');
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(clean);
    utter.voice=voice;
    utter.rate = 0.98;
    window.speechSynthesis.speak(utter);
  }

  let partnerRecognizer = null;
  let partnerListening = false;

  function togglePartnerMic() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      showToast("Voice-to-text not supported here — partner can type in the box.");
      el.partnerReplyBox.focus();
      return;
    }

    if (partnerListening && partnerRecognizer) {
      partnerRecognizer.stop();
      return;
    }

    partnerRecognizer = new SpeechRec();
    if(!('processLocally' in partnerRecognizer)){
      showToast('Local speech recognition unavailable. Type your reply.');
      el.partnerReplyBox.focus();
      return;
    }
    partnerRecognizer.processLocally=true;
    if(partnerRecognizer.processLocally!==true)return;
    partnerRecognizer.lang = "en-US";
    partnerRecognizer.interimResults = true;
    partnerRecognizer.continuous = false;

    partnerRecognizer.onstart = () => {
      partnerListening = true;
      el.btnPartnerMic.textContent = "Listening... (Tap to Stop)";
    };
    partnerRecognizer.onresult = (event) => {
      let transcript = "";
      for (let i = 0; i < event.results.length; i++) {
        transcript += event.results[i][0].transcript;
      }
      el.partnerReplyBox.value = transcript;
    };
    partnerRecognizer.onerror = () => {
      partnerListening = false;
      el.btnPartnerMic.textContent = "Start Mic Reply";
    };
    partnerRecognizer.onend = () => {
      partnerListening = false;
      el.btnPartnerMic.textContent = "Start Mic Reply";
    };
    try { partnerRecognizer.start(); }
    catch { showToast('Local microphone unavailable. Type your reply.'); }
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[ch]));
  }

  // ==========================================================================
  // 11. Event Wiring & Initialization
  // ==========================================================================
  function bindEvents() {
    el.btnStartCam.addEventListener("click", () => {
      if (state.camRunning) stopCamera();
      else startCamera();
    });
    el.btnFlipCam.addEventListener("click", flipCamera);
    el.btnHudFlip.addEventListener("click", flipCamera);
    el.btnComplexity.addEventListener("click", toggleComplexity);

    ui('lexicon').onchange=e=>{
      state.lexicon=e.target.checked?lexiconTrie([...BASE_DICTIONARY,...state.customDictionary]):null;
      state.spelling={};
    };
    // Recognition Mode segmented buttons
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.spelling={};
        state.recognitionMode = btn.getAttribute("data-mode");
        if(state.recognitionMode==='PERSONAL' && !getPracticePool().length)showToast('Record a sign in Motion Trainer first.');
        if(state.practiceActive)nextPracticePrompt();
        showToast(`Mode: ${state.recognitionMode}`);
      });
    });

    // Interactive Demo / Simulator Chips
    document.querySelectorAll(".chip-sim").forEach((chip) => {
      chip.addEventListener("click", () => {
        const simType = chip.getAttribute("data-sim-type");
        const val = chip.getAttribute("data-sim-val");
        if (simType === "sign") {
          el.liveSignLabel.textContent = val;
          el.liveSignSource.textContent = "Simulator";
          el.liveConfidenceText.textContent = "Ranking score: 94%";
          handleRecognizedSign({ label: val, type: "SIGN", confidence: 0.94 });
        } else if (simType === "nmm") {
          if (val === "BROW_RAISE") {
            state.nmm.browRaise = !state.nmm.browRaise;
            el.nmmBrowRaise.textContent = `Eyebrows: ${state.nmm.browRaise ? "Raised" : "Neutral"}`;
            el.nmmBrowRaise.classList.toggle("active", state.nmm.browRaise);
          } else if (val === "HEAD_SHAKE") {
            state.nmm.headShake = !state.nmm.headShake;
            el.nmmHead.textContent = `Head: ${state.nmm.headShake ? "Shaking" : "Neutral"}`;
            el.nmmHead.classList.toggle("active", state.nmm.headShake);
          }
        } else if (simType === "uncertain") {
          addReviewChip({
            kind: "uncertain",
            label: val,
            alt: chip.getAttribute("data-sim-alt"),
            confidence: 0.74,
            type: "SIGN"
          });
          showToast(`Queued uncertain sign "${val}" (74%)`);
        } else if (simType === "spell") {
          pushUndoSnapshot();
          state.glossTokens.push({ text: val, isSpelled: false });
          renderTranscripts();
          checkFingerspelledAutoFix(val);
        }
      });
    });

    // Transcript & Undo Controls
    el.btnUndo.addEventListener("click", undoLastAction);
    el.btnConvUndo.addEventListener("click", undoLastAction);
    el.btnRefreshEnglish.addEventListener("click", () => {
      el.englishOutput.value = translateGlossToEnglish(el.glossOutput.textContent);
      el.convBigCaption.textContent = el.englishOutput.value;
    });
    el.btnCopyEnglish.addEventListener("click", async () => {
      const txt = el.englishOutput.value.trim();
      if (!txt) return showToast("Nothing to copy");
      try {
        await navigator.clipboard.writeText(txt);
        showToast("Copied English caption to clipboard!");
      } catch (_) {
        el.englishOutput.select();
        document.execCommand("copy");
        showToast("Copied text!");
      }
    });
    el.btnSpeakEnglish.addEventListener("click", () => speakText(el.englishOutput.value));
    el.btnConvSpeak.addEventListener("click", () => speakText(el.convBigCaption.textContent));

    el.btnAddSpace.addEventListener("click", () => {
      insertWordBoundary();
      showToast("Word boundary added");
    });
    el.btnAddPeriod.addEventListener("click", () => appendGlossToken("."));
    el.btnBackspace.addEventListener("click", () => {
      if (!state.glossTokens.length) return;
      pushUndoSnapshot();
      state.glossTokens.pop();
      renderTranscripts();
    });

    const clearTranscript = () => {
      state.spelling={};
      state.frameBuffer.length=0;
      pushUndoSnapshot();
      state.glossTokens = [];
      ui('resetCues').click();
      state.reviewQueue = [];
      renderTranscripts();
      renderReviewQueue();
    };
    el.btnClearAll.addEventListener("click", clearTranscript);
    el.btnConvClear.addEventListener("click", clearTranscript);

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((t) => {
          t.classList.remove("active");
          t.setAttribute("aria-selected", "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        tab.setAttribute("aria-selected", "true");
        document.getElementById(tab.getAttribute("data-tab")).classList.add("active");
      });
    });

    // Motion Recorder & JSON Import/Export
    el.btnRecordTake.addEventListener("click", startRecordingTake);
    el.btnExportJson.addEventListener("click", exportCustomSignsJson);
    el.importJsonInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) importCustomSignsJson(e.target.files[0]);
      e.target.value = "";
    });

    // Practice Test
    el.btnStartPractice.addEventListener("click", startPracticeDrill);
    el.btnSimPracticeHit.addEventListener("click", () => gradePracticeAttempt(state.practiceTarget));
    el.btnSkipPractice.addEventListener("click", () => gradePracticeAttempt("MISSED"));

    // AI Models & Sliders
    el.btnTrainTfjs.addEventListener("click", trainTfjsModel);
    el.onnxFileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) loadOnnxModelFile(e.target.files[0]);
    });
    el.onnxLabelsInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) loadOnnxLabelsFile(e.target.files[0]);
      e.target.value='';
    });

    el.confGateSlider.addEventListener("input", () => {
      state.confGate = Number(el.confGateSlider.value) / 100;
      el.confGateVal.textContent = `${el.confGateSlider.value}%`;
    });
    ui('handPreference').onchange=e=>{
      state.dominantHand=e.target.value;
      if(state.isRecordingTake)state.recordedFrames=[];
      state.side=null;
      state.spelling={};
      state.frameBuffer.length=state.indexTrail.length=state.pinkyTrail.length=0;
      state.candidateLabel=null;
      state.candidateStartTime=0;
    };
    el.dwellSlider.addEventListener("input", () => {
      state.dwellMs = Number(el.dwellSlider.value) * 10;
      el.dwellVal.textContent = `${(state.dwellMs / 1000).toFixed(2)}s`;
    });
    el.btnAddDictWord.addEventListener("click", () => {
      const w = el.customDictInput.value.trim().toUpperCase();
      if (!w) return;
      state.customDictionary.add(w);
      try{localStorage.setItem('asl-personal-words',JSON.stringify([...state.customDictionary]));}catch{}
      renderBank();
      if(state.lexicon)state.lexicon=lexiconTrie([...BASE_DICTIONARY,...state.customDictionary]);
      el.customDictInput.value = "";
      showToast(`Added "${w}" to personal dictionary`);
    });

    // Full-Screen Conversation Mode
    el.btnConversationMode.addEventListener("click", () => {
      el.convBigCaption.textContent = el.englishOutput.value || "Waiting for signs...";
      el.convGlossSub.textContent = expressionText(state.glossTokens) || "—";
      el.conversationModal.classList.remove("hidden");
    });
    el.btnCloseConv.addEventListener("click", () => {
      el.conversationModal.classList.add("hidden");
    });
    el.btnPartnerMic.addEventListener("click", togglePartnerMic);
    document.querySelectorAll(".chip-reply").forEach((chip) => {
      chip.addEventListener("click", () => {
        el.partnerReplyBox.value = chip.getAttribute("data-reply");
      });
    });
  }

  // Separate tracking buffers keep clip analysis out of the live transcript.
  const ui = id => document.getElementById(id);
  function clipReader() {
    const session = {...state, wasDual:false, observedAt:null, wasDual:false, dropout:false, lastCommittedType:null, frameBuffer:[], indexTrail:[], pinkyTrail:[],v6Buffer:[],side:null,
      nmm:{browRaise:false,browFurrow:false,headShake:false,headNod:false,noseXHistory:[],noseYHistory:[]}};
    const engine = makeEngine(session);
    return async (results,time) => {
      const input=engine.track(results,time*1000);
      const prediction=input.handCount&&!input.occluded?await engine.classifyWithModelsAndRules(input):null;
      const row={time,hands:input.handCount,faceVisible:!!session.nmm.faceVisible,expressions:cuesOf(session.nmm),...prediction};
      const frame=input.frame;
      row.rawLeftObserved=frame.raw[0];
      row.rawRightObserved=frame.raw[1];
      Object.defineProperties(row,{
        leftMask:{enumerable:true,get:()=>frame.f[153]},
        rightMask:{enumerable:true,get:()=>frame.f[154]}
      });
      Object.defineProperty(row,'feature',{value:input.occluded?null:input.feat});
      return row;
    };
  }

  function segments(rows,fps) {
    const groups=[];
    for(const r of rows) {
      if(!r.label) continue;
      const last=groups.at(-1);
      if(last && last.label===r.label && r.time-last.end<1.5/fps) {
        last.end=r.time;
        last.count++;
        last.total+=r.confidence;
      } else groups.push({label:r.label,start:r.time,end:r.time,count:1,total:r.confidence});
    }
    return groups.filter(g=>g.count>=Math.max(2,Math.ceil(.16*fps)))
      .map(g=>({start:g.start,end:g.end,label:g.label,score:Math.round(100*g.total/g.count)}));
  }

  function wordError(reference,attempt) {
    const words=s=>s.toLowerCase().match(/[a-z0-9]+(?:['’][a-z0-9]+)*/g)||[];
    const a=words(reference), b=words(attempt);
    if(!a.length || !b.length) return null;
    let row=Array.from({length:b.length+1},(_,i)=>i);
    for(const token of a) {
      const next=[row[0]+1];
      b.forEach((w,i)=>next.push(Math.min(row[i+1]+1,next[i]+1,row[i]+Number(token!==w))));
      row=next;
    }
    return Math.round(100*row[b.length]/a.length);
  }

  // CTC decoder. Load compatible local ONNX weights in Letters mode.
  function canonicalizeFingerspellingHand(hand,side='R'){
    if(hand?.length!==21)return null;
    const wrist=hand[0], scale=Math.max(.04,dist3(wrist,hand[9]));
    const out=new Float32Array(63);
    hand.forEach((p,i)=>{
      out[3*i]=(p.x-wrist.x)*(side==='L'?-1:1)/scale;
      out[3*i+1]=(p.y-wrist.y)/scale;
      out[3*i+2]=((p.z??0)-(wrist.z??0))/scale;
    });
    return out;
  }

  function validateCTC(rows,vocab,blank){
    if(!Number.isInteger(blank)||blank<0||blank>=vocab.length||
       new Set(vocab).size!==vocab.length||vocab.some((v,i)=>i!==blank&&v.length!==1))
      throw Error('Expected unique characters and a blank');
    for(const row of rows)if(row.length!==vocab.length||!row.some(Number.isFinite)||
      row.some(x=>!Number.isFinite(x)&&x!==-Infinity))throw Error('Invalid CTC frame');
  }

  function ctcGreedyDecode(rows,vocab,blank=0){
    validateCTC(rows,vocab,blank);
    let prev=-1,text='';
    for(const row of rows){
      const id=row.indexOf(Math.max(...row));
      if(id!==prev&&id!==blank)text+=vocab[id];
      prev=id;
    }
    return text;
  }

  function ctcPrefixBeamDecode(rows,vocab,{blankId=0,beamWidth=5,trie=null}={}){
    validateCTC(rows,vocab,blankId);
    if(!Number.isInteger(beamWidth)||beamWidth<1)throw Error('Invalid beam width');
    const add=(a,b)=>Math.max(a,b)===-Infinity?-Infinity:
      Math.max(a,b)+Math.log1p(Math.exp(-Math.abs(a-b)));
    const total=pair=>add(pair[0],pair[1]);
    // Track log mass ending in blank and nonblank separately for each prefix.
    const rank=([text,mass])=>total(mass)+prefixBonus(text,trie);
    let beams=new Map([['',[0,-Infinity]]]);
    for(const row of rows){
      const next=new Map();
      function emit(key,slot,value){
        if(value===-Infinity)return;
        const pair=next.get(key)??[-Infinity,-Infinity];
        pair[slot]=add(pair[slot],value);
        next.set(key,pair);
      }
      for(const [prefix,mass] of beams){
        const sum=total(mass);
        emit(prefix,0,sum+row[blankId]);
        row.forEach((score,id)=>{
          if(id===blankId)return;
          const ch=vocab[id], repeat=prefix.endsWith(ch);
          if(repeat)emit(prefix,1,mass[1]+score);
          emit(prefix+ch,1,(repeat?mass[0]:sum)+score);
        });
      }
      beams=new Map([...next].sort((a,b)=>rank(b)-rank(a)).slice(0,beamWidth));
    }
    return [...beams].map(([text,mass])=>({text,logProb:total(mass)}));
  }

  function characterErrorRate(reference,hypothesis){
    const normalize=s=>Array.from(s.toUpperCase().trim().replace(/\s+/g,' '));
    const a=normalize(reference),b=normalize(hypothesis);
    if(!a.length)return b.length?null:0;
    let row=Array.from({length:b.length+1},(_,i)=>i);
    for(const ch of a){
      const next=[row[0]+1];
      b.forEach((v,i)=>next.push(Math.min(row[i+1]+1,next[i]+1,row[i]+Number(ch!==v))));
      row=next;
    }
    return Number((100*row[b.length]/a.length).toFixed(2));
  }

  function stepTime(time,direction,rate,duration){
    return Math.min(duration,Math.max(0,(Math.round(time*rate)+direction)/rate));
  }

  async function primeVideo(video){
    try { await video.play(); } catch { /* Manual playback may be required. */ }
    finally { video.pause(); }
  }

  // Half-open sample intervals let a facial cue span multiple hand candidates.
  function expressionRuns(rows,fps,duration){
    const runs=[], active=new Map();
    for(const row of rows){
      const keys=row.faceVisible?row.expressions:['faceGap'];
      for(const key of active.keys())if(!keys.includes(key))active.delete(key);
      for(const key of keys){
        let run=active.get(key);
        if(!run || row.time-run.end>.5/fps){
          run={key,start:row.time,end:row.time,samples:0};
          runs.push(run);
          active.set(key,run);
        }
        run.end=Math.min(duration,row.time+1/fps);
        run.samples++;
      }
    }
    return runs.filter(r=>r.samples>=Math.max(2,Math.ceil(.12*fps)));
  }

  function acceptedSequence(entries){
    return entries.filter(e=>e.decision==='keep'&&e.gloss.trim())
      .sort((a,b)=>a.start-b.start).map(e=>e.gloss.trim()).join(' ');
  }

  function makeCaption(start,end,duration,text,items,editing){
    const from=Math.round(start*1000),to=Math.round(end*1000);
    const body=text.replace(/\r\n?/g,'\n').split('\n').map(s=>s.trim()).filter(Boolean).join('\n');
    if(!body)throw Error('Enter caption text.');
    if(![start,end,duration].every(Number.isFinite)||start<0||from>=to||to>Math.round(duration*1000))
      throw Error('Set a start and a later end within the video.');
    if(items.some(c=>c!==editing&&c.from<to&&c.to>from))
      throw Error('This time overlaps another caption. Adjust the trim or edit the existing caption.');
    return {from,to,body};
  }
  function cueClock(ms){
    const pad=n=>String(n).padStart(2,'0');
    return pad(Math.floor(ms/3600000))+':'+pad(Math.floor(ms/60000)%60)+':'+pad(Math.floor(ms/1000)%60)+'.'+String(ms%1000).padStart(3,'0');
  }
  function captionFile(items){
    const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
    return 'WEBVTT\n\n'+[...items].sort((a,b)=>a.from-b.from)
      .map(c=>cueClock(c.from)+' --> '+cueClock(c.to)+'\n'+escape(c.body)).join('\n\n')+'\n';
  }

  function setupLab(){
    const video=ui('clip'),file=ui('clipFile'),scan=ui('scan'),stop=ui('cancelScan');
    let url, cancelled=false, rows=[], hits=[], fps, replayEnd=null;
    const markers=ui('timeline');
    let runs=[],entries=[];
    let captions=[],editing=null,history=[],cards=[];
    const speed=()=>Number(ui('reviewSpeed').value)||.5;
    ui('reviewSpeed').onchange=()=>{video.playbackRate=speed();};
    const captionStatus=text=>ui('captionStatus').textContent=text;
    function captionAtPlayhead(){
      const ms=Math.round(video.currentTime*1000);
      ui('reviewClock').textContent=(ms/1000).toFixed(3)+' s';
      const current=captions.find(c=>c.from<=ms&&ms<c.to);
      ui('captionPreview').hidden=!captions.length;
      ui('captionPreview').textContent=current?.body||'';
      cards.forEach((card,i)=>card.setAttribute('aria-current',String(captions[i]===current)));
    }
    function canLeaveCaption(){
      return ui('captionInput').value===(editing?.body||'')||window.confirm('Discard the unsaved caption text?');
    }
    function finishEdit(){
      editing=null;ui('captionInput').value='';
      ui('saveCaption').textContent='Add caption';ui('cancelCaption').hidden=true;
    }
    function renderCaptions(){
      const list=ui('captionItems');list.replaceChildren();cards=[];
      ui('exportVtt').disabled=!captions.length;
      ui('undoCaption').disabled=!history.length;
      for(const c of captions){
        const card=document.createElement('article'),body=document.createElement('p');
        const actions=document.createElement('div');actions.className='labrow';
        const when=cueClock(c.from).slice(3)+' – '+cueClock(c.to).slice(3);
        body.textContent=c.body;
        const setTrim=()=>{
          ui('fromSec').value=(c.from/1000).toFixed(3);ui('toSec').value=(c.to/1000).toFixed(3);
          video.currentTime=c.from/1000;
        };
        function action(label,fn){
          const btn=document.createElement('button');btn.textContent=label;
          btn.setAttribute('aria-label',label==='Play'?'Play '+when:label+' caption at '+when);
          btn.onclick=fn;actions.append(btn);
        }
        action('Play',()=>{
          revealPlayer();video.currentTime=c.from/1000;
          video.playbackRate=speed();replayEnd=c.to/1000;
          video.play().catch(()=>report('Tap Play to preview.'));
        });
        action('Edit',()=>{
          if(c===editing){ui('captionInput').focus();return;}
          if(!canLeaveCaption())return;
          video.pause();replayEnd=null;setTrim();editing=c;
          ui('captionInput').value=c.body;ui('cancelCaption').hidden=false;
          ui('saveCaption').textContent='Save changes';captionStatus('Editing '+when);
          ui('captionInput').focus();
        });
        action('Delete',()=>{
          if(c===editing&&!canLeaveCaption())return;
          remember();captions=captions.filter(item=>item!==c);
          if(editing===c)finishEdit();
          renderCaptions();captionStatus('Caption removed. Use Undo to restore it.');
          ui('undoCaption').focus();
        });
        card.append(body,actions);card.setAttribute('aria-label',when);
        const time=document.createElement('small');time.textContent=when;card.append(time);
        cards.push(card);list.append(card);
      }
      captionAtPlayhead();
    }
    function remember(){history.push(captions);if(history.length>30)history.shift();}
    ui('saveCaption').onclick=()=>{
      const field=ui('captionInput');
      let cue;
      try{cue=makeCaption(ui('fromSec').valueAsNumber,ui('toSec').valueAsNumber,video.duration,field.value,captions,editing);}
      catch(err){captionStatus(err.message);return;}
      remember();captions=[...captions.filter(c=>c!==editing),cue].sort((a,b)=>a.from-b.from);
      finishEdit();renderCaptions();captionStatus(captions.length+' saved in this tab. Choose a new range or download VTT.');
    };
    ui('cancelCaption').onclick=()=>{finishEdit();captionStatus('Edit cancelled.');};
    ui('undoCaption').onclick=()=>{
      if(!history.length||!canLeaveCaption())return;
      captions=history.pop();finishEdit();renderCaptions();captionStatus('Last caption change undone.');
    };
    ui('exportVtt').onclick=()=>{
      if(!captions.length)return;
      const a=document.createElement('a');
      a.href=URL.createObjectURL(new Blob([captionFile(captions)],{type:'text/vtt;charset=utf-8'}));
      a.download='reviewed-captions.vtt';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
      captionStatus(captions.length+' saved captions included. Unsaved typing stays in the editor.');
    };
    function clearSequence(){
      runs=[];entries=[];
      ui('sequenceReview').hidden=true;
      ui('extraGloss').value=ui('insertStatus').textContent='';
      ui('decisionList').replaceChildren();ui('cueRuns').replaceChildren();
      ui('sequenceText').textContent='';
    }
    function revealPlayer(){
      const rect=video.getBoundingClientRect?.();
      if(rect&&(rect.top<0||rect.bottom>window.innerHeight))video.scrollIntoView({block:'center'});
    }
    function playRange(start,end){
      revealPlayer();
      ui('fromSec').value=start.toFixed(3);
      ui('toSec').value=end.toFixed(3);
      video.currentTime=Math.max(0,start-.25);video.playbackRate=speed();
      replayEnd=Math.min(video.duration,end+.25);
      video.play().catch(()=>report('Tap Play to review this moment.'));
    }
    const interval=e=>e.start.toFixed(2)+'–'+e.end.toFixed(2)+'s';
    const cueLabel=k=>k==='faceGap'?'Face out of view':cueNames[k];
    function updateProgress(){
      const count=key=>entries.filter(e=>e.decision===key).length;
      ui('reviewProgress').textContent=count('pending')+' pending · '+count('keep')+' kept · '+count('skip')+' skipped';
      ui('sequenceText').textContent=acceptedSequence(entries)||'No signs accepted yet.';
    }
    function renderDecisions(){
      const list=ui('decisionList');list.replaceChildren();
      entries.sort((a,b)=>a.start-b.start);
      for(const e of entries){
        const card=document.createElement('article'), replay=document.createElement('button');
        replay.textContent=interval(e)+' · '+(e.manual?'Manual':e.label+' · '+e.score+'/100');
        replay.onclick=()=>playRange(e.start,e.end);
        const cues=document.createElement('p');
        const overlapping=runs.filter(r=>r.start<e.end-1e-6&&r.end>e.start+1e-6);
        cues.textContent=[...new Set(overlapping.map(r=>cueLabel(r.key)))].join(' · ')||'No sustained face cue';
        const field=document.createElement('input');field.value=e.gloss;field.maxLength=80;
        field.setAttribute('aria-label','Gloss at '+interval(e));
        const actions=document.createElement('div');actions.className='labrow';
        const keep=document.createElement('button'), skip=document.createElement('button');
        function refresh(){
          keep.disabled=!e.gloss.trim();
          keep.textContent=e.decision==='keep'?'Kept · undo':'Keep';
          skip.textContent=e.decision==='skip'?'Skipped · undo':'Skip';
          keep.setAttribute('aria-pressed',String(e.decision==='keep'));
          skip.setAttribute('aria-pressed',String(e.decision==='skip'));
        }
        for(const [btn,key] of [[keep,'keep'],[skip,'skip']]){
          btn.onclick=()=>{e.decision=e.decision===key?'pending':key;refresh();updateProgress();};
          actions.append(btn);
        }
        field.oninput=()=>{e.gloss=field.value;e.decision='pending';refresh();updateProgress();};
        refresh();card.append(replay,cues,field,actions);list.append(card);
      }
      updateProgress();
    }
    function showSequence(){
      if(!rows.length)return;
      runs=expressionRuns(rows,fps,video.duration);
      ui('sequenceReview').hidden=false;
      ui('faceCoverage').textContent='Face tracked in '+rows.filter(r=>r.faceVisible).length+' of '+rows.length+' samples · '+runs.length+' sustained cues or gaps';
      for(const r of runs){
        const btn=document.createElement('button');
        btn.textContent=interval(r)+' · '+cueLabel(r.key);
        if(r.key==='faceGap')btn.className='face-gap';
        btn.onclick=()=>playRange(r.start,r.end);
        ui('cueRuns').append(btn);
      }
      entries=hits.map(h=>({...h,end:Math.min(video.duration,h.end+1/fps),gloss:h.label,decision:'pending',manual:false}));
      renderDecisions();
    }
    ui('insertGloss').onclick=()=>{
      const start=ui('fromSec').valueAsNumber,end=ui('toSec').valueAsNumber,gloss=ui('extraGloss').value.trim();
      const status=ui('insertStatus');
      if(!gloss||!(start>=0&&end>start&&end<=Math.min(video.duration,rows.length/fps)+.00051))
        return status.textContent='Enter a gloss and a valid trim within the scanned portion.';
      entries.push({start,end:Math.min(end,video.duration,rows.length/fps),gloss,decision:'keep',manual:true});
      ui('extraGloss').value='';status.textContent='Added '+gloss+'.';
      renderDecisions();
    };
    function step(direction){
      if(!Number.isFinite(video.duration)||!stop.disabled)return;
      video.pause();
      replayEnd=null;
      video.currentTime=stepTime(video.currentTime,direction,Number(ui('rate').value),video.duration);
    }
    ui('prevFrame').onclick=()=>step(-1);
    ui('nextFrame').onclick=()=>step(1);
    video.onkeydown=ui('reviewTools').onkeydown=e=>{
      if(['INPUT','TEXTAREA','SELECT'].includes(e.target?.tagName))return;
      if(e.key!=='ArrowLeft' && e.key!=='ArrowRight')return;
      e.preventDefault();
      step(e.key==='ArrowLeft'?-1:1);
    };
    for(const [button,field] of [['trimStart','fromSec'],['trimEnd','toSec']]){
      ui(button).onclick=()=>{ui(field).value=video.currentTime.toFixed(3);};
    }
    ui('playTrim').onclick=()=>{
      const start=ui('fromSec').valueAsNumber,end=ui('toSec').valueAsNumber;
      if(!(start>=0 && end>start && end<=video.duration+.001))return report('Choose a valid start and end.');
      revealPlayer();replayEnd=end;
      video.currentTime=start;
      video.playbackRate=speed();
      video.play().catch(()=>report('Tap Play to preview.'));
    };
    const report=s=>ui('report').textContent=s;
    function compare(){
      const rates={};
      for(const key of ['draft','pixel']) rates[key]=wordError(ui('truth').value,ui(key).value);
      ui('scores').textContent=['draft','pixel'].map(k=>
        (k==='draft'?'Reviewed':'Pixel')+' WER · '+(rates[k]===null?'Pending':rates[k]+'%')).join('\n');
      return rates;
    }
    for(const key of ['draft','pixel','truth']){
      ui(key).maxLength=2000;
      ui(key).oninput=compare;
    }
    compare();
    video.ontimeupdate=()=>{
      if(!stop.disabled)return;
      captionAtPlayhead();
      if(replayEnd!==null && video.currentTime>=replayEnd){video.pause();replayEnd=null;}
    };
    video.onloadeddata=()=>{
      video.playbackRate=speed();
      ui('captionTools').disabled=!(video.duration>0 && video.duration<=60);
      scan.disabled=!(video.duration>0 && video.duration<=60);
      report(scan.disabled?'Choose a clip up to 60 seconds.':video.duration.toFixed(2)+' seconds • Ready');
    };
    video.onerror=()=>{scan.disabled=ui('captionTools').disabled=true;report('Cannot decode this file. Try a browser-compatible MP4.');};
    file.onchange=()=>{
      if(!file.files.length)return;
      if((captions.length||ui('captionInput').value.trim()||entries.some(e=>e.decision!=='pending'||e.gloss!==e.label)||['draft','truth','pixel'].some(k=>ui(k).value.trim())) &&
        !window.confirm('Changing recordings clears review edits and captions. Cancel to export them first.')){
        file.value='';return;
      }
      if(url)URL.revokeObjectURL(url);
      captions=[];history=[];finishEdit();renderCaptions();captionStatus('');
      ui('captionTools').disabled=true;
      rows=[];hits=[];replayEnd=null;clearSequence();
      ui('matches').replaceChildren();markers.replaceChildren();
      for(const k of ['draft','pixel','truth','signName','fromSec','toSec'])ui(k).value='';
      ui('learnStatus').textContent='';
      compare();scan.disabled=ui('learn').disabled=ui('saveLab').disabled=true;
      ui('done').value=0;
      video.src=url=URL.createObjectURL(file.files[0]);
    };
    stop.onclick=()=>{cancelled=true;report('Stopping after this frame…');};
    ui('learn').onclick=async()=>{
      const name=ui('signName').value.trim().toUpperCase();
      const start=ui('fromSec').valueAsNumber,end=ui('toSec').valueAsNumber;
      const say=t=>ui('learnStatus').textContent=t;
      if(!LABEL_REGEX.test(name))return say('Enter a short English label.');
      if(!(start>=0 && end>start && end<=Math.min(video.duration,rows.length/fps)+.001 && end-start<=4))
        return say('Choose up to 4 seconds within the scanned portion.');
      const selected=rows.filter(r=>r.time>=start && r.time<=end);
      const features=selected.filter(r=>r.hands&&r.feature).map(r=>({ms:r.time*1000,feat:r.feature}));
      const flat=resampleSequence(features);
      if(!flat || end-features.at(-1).ms/1000>.15 || features.length<selected.length*.7)
        return say('Use 12 or 24 fps with at least 1.15 s of tracking and no gap over 150 ms.');
      const takes=[...(state.customSigns[name]?.takes||[]),flat];
      await saveSignToDB({label:name,takes,updatedAt:Date.now()});
      say('Added '+name+' • take '+takes.length+' to this session. Test with a different recording.');
    };
    function seek(t){
      if(Math.abs(video.currentTime-t)<.002 && !video.seeking && video.readyState>=2)return Promise.resolve();
      return new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>{video.onseeked=null;reject(Error('Seek timed out'));},8000);
        video.onseeked=()=>{clearTimeout(timer);video.onseeked=null;resolve();};
        video.currentTime=t;
      });
    }
    scan.onclick=async()=>{
      if(state.camRunning || state.isRecordingTake){report('Stop camera and recording first.');return;}
      if(entries.some(e=>e.decision!=='pending'||e.gloss!==e.label)&&!window.confirm('Rescanning clears sign decisions. Cancel to export JSON first. Timed captions stay in this tab.'))return;
      const previous=el.btnStartCam.disabled;
      el.btnStartCam.disabled=scan.disabled=file.disabled=ui('rate').disabled=ui('learn').disabled=ui('saveLab').disabled=true;
      ui('reviewTools').disabled=ui('captionTools').disabled=ui('reviewSpeed').disabled=true;
      el.onnxFileInput.disabled=el.onnxLabelsInput.disabled=true;
      cancelled=false;stop.disabled=false;video.pause();video.controls=false;replayEnd=null;
      fps=Number(ui('rate').value);rows=[];hits=[];clearSequence();ui('matches').replaceChildren();markers.replaceChildren();
      const count=Math.ceil(video.duration*fps);
      ui('done').value=0;report('Loading motion tracking…');
      let tracker;
      try{
        await primeVideo(video);
        tracker=new Holistic({locateFile:f=>'https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/'+f});
        tracker.setOptions({modelComplexity:state.liteMode?0:1,smoothLandmarks:true,enableSegmentation:false,
          refineFaceLandmarks:false,minDetectionConfidence:.55,minTrackingConfidence:.55});
        const read=clipReader();
        let pending;
        tracker.onResults(result=>{pending=read(result,rows.length/fps);});
        for(let i=0;i<count&&!cancelled;i++){
          await seek(i/fps);
          pending=null;
          await tracker.send({image:video});
          if(!pending)throw Error('No tracker response');
          rows.push(await pending);
          ui('done').value=rows.length/count;
          report('Analyzing frame '+rows.length+' of '+count);
        }
        hits=segments(rows,fps);showSequence();
        for(const h of hits){
          const btn=document.createElement('button');
          btn.textContent=h.start.toFixed(2)+'s · '+h.label+' · '+h.score+'/100';
          btn.onclick=()=>{
            revealPlayer();
            ui('fromSec').value=h.start.toFixed(3);
            ui('toSec').value=Math.min(video.duration,h.end+1/fps).toFixed(3);
            video.currentTime=Math.max(0,h.start-.25);video.playbackRate=speed();
            replayEnd=Math.min(video.duration,h.end+.35);
            video.play().catch(()=>report('Tap Play to review the selected moment.'));
          };
          ui('matches').append(btn);
          const marker=document.createElement('button');
          marker.style.left=100*h.start/video.duration+'%';
          marker.style.width=100*(h.end-h.start)/video.duration+'%';
          marker.title=btn.textContent;
          marker.setAttribute('aria-label',btn.textContent);
          marker.onclick=btn.onclick;
          markers.append(marker);
        }
        report((cancelled?'Partial scan. ':'')+rows.filter(r=>r.hands).length+'/'+rows.length+
          ' frames observed • '+rows.filter(r=>!r.hands&&(r.leftMask||r.rightMask)).length+
          ' additional frames estimated • '+hits.length+' candidates for review. No automatic translation.');
        ui('learn').disabled=ui('saveLab').disabled=!rows.length;
      }catch(err){console.warn(err);report('Scan failed. Check model access, WebGL and video format, then retry.');}
      finally{
        ui('reviewTools').disabled=ui('captionTools').disabled=ui('reviewSpeed').disabled=false;
        el.onnxFileInput.disabled=el.onnxLabelsInput.disabled=false;
        stop.disabled=true;
        try{await tracker?.close();}catch{}
        video.controls=true;video.currentTime=0;
        el.btnStartCam.disabled=previous;
        scan.disabled=file.disabled=ui('rate').disabled=false;
      }
    };
    ui('saveLab').onclick=()=>{
      const data={fps,duration:video.duration,partial:rows.length<Math.ceil(video.duration*fps),
        frames:rows,candidates:hits,englishCaptionsMs:captions,expressionRuns:runs,reviewDecisions:entries,acceptedGloss:acceptedSequence(entries),reviewed:ui('draft').value,pixelManual:ui('pixel').value,
        reference:ui('truth').value,wordErrorPercent:compare()};
      const a=document.createElement('a');
      a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      a.download='asl-review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
    };
  }
  if(ui('lab'))setupLab();

  // Boot
  if (!window.isSecureContext) {
    el.insecureBanner.classList.remove("hidden");
  }
  el.btnComplexity.textContent = state.liteMode ? "Lite Mode" : "High Detail";
  try{
    const words=JSON.parse(localStorage.getItem('asl-personal-words')||'[]');
    for(const word of words)if(typeof word==='string')state.customDictionary.add(word);
  }catch{}
  setupGloss();
  bindEvents();
  restorePersonal();
  loadCustomSignsFromDB();
})();
