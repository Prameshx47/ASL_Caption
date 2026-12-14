import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const src=fs.readFileSync(new URL('../script.js',import.meta.url),'utf8');
function load(now=()=>1000,overrides={}){
  const el={focus(){},querySelectorAll(){return [];},value:"64",classList:{add(){},toggle(){},remove(){}},style:{},getContext:()=>({clearRect(){}})};
  const box={Holistic:class {setOptions(){} onResults(fn){this.callback=fn;} async send(){}},clearTimeout(){},setTimeout(){},ort:{env:{wasm:{}},Tensor:class {constructor(type,data,dims){Object.assign(this,{type,data,dims})}}},window:{innerWidth:1200},document:{getElementById:()=>el},performance:{now},console};
  Object.assign(box,overrides);
  const code=src.slice(0,src.indexOf('  // Boot')).replace("if(ui('lab'))setupLab();",'')
    .replace('drawHolisticSkeleton(ctx, canvas.width, canvas.height, results);','');
  vm.runInNewContext(code+'globalThis.api={makeCaption,captionFile,acceptedSequence,expressionRuns,practiceSteps,lessons,lessonTokens,cueMatch,startCalibration,sampleFace,LETTERS,bankWords,getPracticePool,addGloss,commitSignToken,editCueRange,expressionText,measureFace,cuesOf,undoLastAction,relativeBeamMass,handFeatures129,BASE_DICTIONARY,lexiconTrie,prefixBonus,agreeLetters,alignSymbols,speakText,togglePartnerMic,setupLab,scoreTemplates,workerChannel,openModel,templateMatches,splitTakes,metrics,evaluate,fitTemperature,savePersonal,restorePersonal,trainTfjsModel,latestQueue,resampleSequence,activePose,uncertain,distribution,decodeCTC,stepTime,primeVideo,accuracyText,processFrame,initHolisticIfNeeded,ort,makeEngine,stopActiveStream,exclusive,loadOnnxModelFile,loadOnnxLabelsFile,LABEL_REGEX,canonicalizeFingerspellingHand,ctcGreedyDecode,ctcPrefixBeamDecode,characterErrorRate,state,track,clipReader,segments,translateGlossToEnglish,wordError,flattenFrameBuffer,modelShape,onHolisticResults};})();',box);
  return box.api;
}
const hand=(x=.5)=>Array.from({length:21},(_,i)=>({x:x+i*.003,y:.5-i*.003,z:0}));
const R={rightHandLandmarks:hand()}, L={leftHandLandmarks:hand()};
const face=(x=.5,d=.028)=>({faceLandmarks:{10:{x:.5,y:.2},152:{x:.5,y:.4},1:{x,y:.3},159:{x:.45,y:.26},105:{x:.45,y:.26-d}}});

test('held sign survives flicker and unlocks after a sustained absence',async()=>{
  let t=0;
  const a=load(()=>t);
  Object.assign(a.state,{fsmState:'WAIT_FOR_RELEASE',lockedLabel:'HELLO'});
  for(t of [0,33,150]){await a.onHolisticResults({});assert.equal(a.state.lockedLabel,'HELLO');}
  t=151;
  await a.onHolisticResults({});
  assert.equal(a.state.lockedLabel,null);
  assert.equal(a.state.fsmState,'IDLE');
});
test('visible unmatched hand releases only after 250 ms',async()=>{
  let t=0;
  const a=load(()=>t);
  Object.assign(a.state,{recognitionMode:'NUMBERS',fsmState:'WAIT_FOR_RELEASE',lockedLabel:'1'});
  const neutral={rightHandLandmarks:hand().map((p,i)=>({...p,x:i===4?.1:p.x,y:.5}))};
  for(t of [0,249]){await a.onHolisticResults(neutral);assert.equal(a.state.lockedLabel,'1');}
  t=250;
  await a.onHolisticResults(neutral);
  assert.equal(a.state.lockedLabel,null);
});
test('dominant hand is stable across entry and short occlusion in both directions',()=>{
  for(const [main,other,preference] of [[L,R,'LEFT'],[R,L,'RIGHT'],[L,R,'AUTO']]){
    const a=load();
    a.state.dominantHand=preference;
    a.track(main,0);
    assert.equal(a.track({...main,...other},33).domHand,Object.values(main)[0]);
    assert.ok(a.track(other,65).occluded);
    assert.equal(a.state.frameBuffer.length,2);
    a.track(main,100);
    assert.equal(a.state.frameBuffer.length,3);
    a.track(other,133);
    assert.equal(a.state.frameBuffer.length,1);
  }
});
test('same-time frames retained, backward time resets history',()=>{
  const a=load();
  for(const t of [1,1])a.track(R,t);
  assert.equal(a.state.v6Buffer.length,2);
  a.track(R,0);
  assert.equal(a.state.v6Buffer.length,1);
});
test('bilateral brows recover after a raised start',()=>{
  const a=load();
  function sample(gap,t){
    const f=face(.5,gap);
    Object.assign(f.faceLandmarks,{33:{x:.43,y:.26},263:{x:.57,y:.26},386:{x:.55,y:.26},334:{x:.55,y:.26-gap}});
    a.track(f,t);
  }
  sample(.05,0);
  const initial=a.state.nmm.base;
  for(let i=100;i<=4000;i+=100)sample(.025,i);
  assert.ok(a.state.nmm.base<initial);
});
test('CTC merges holds, preserves doubled letters, CER counts punctuation, mirrored X',()=>{
  const a=load(),v=['_','A','L','O'];
  const rows=[1,1,2,2,0,2,3].map(i=>v.map((_,j)=>Math.log(i===j?.97:.01)));
  assert.equal(a.ctcGreedyDecode(rows,v),'ALLO');
  assert.equal(a.ctcPrefixBeamDecode(rows,v)[0].text,'ALLO');
  assert.equal(a.characterErrorRate('HELLO','HELO'),20);
  assert.equal(a.characterErrorRate('A-B','AB'),33.33);
  const canon=a.canonicalizeFingerspellingHand;
  assert.equal(canon(hand(),'L')[3],-canon(hand(),'R')[3]);
  assert.throws(()=>a.ctcGreedyDecode([[0]],v));
});
test('labels use the same rules in all three paths',()=>{
  const a=load();
  assert.equal(src.match(/LABEL_REGEX\.test/g).length,3);
  for(const s of ["DON'T",'A_B','A'.repeat(40)])assert.ok(a.LABEL_REGEX.test(s));
  for(const s of ['A/B','A'.repeat(41)])assert.ok(!a.LABEL_REGEX.test(s));
});
test('parallel clip classifiers serialize ONNX and queue recovers from failure',async()=>{
  const a=load();
  await assert.rejects(a.exclusive(()=>{throw Error('failed run');}));
  let active=0,peak=0;
  a.state.onnxShape=[1,4,161];
  a.state.onnxSession={inputNames:['x'],outputNames:['y'],async run(){
    peak=Math.max(++active,peak);
    await new Promise(resolve=>setImmediate(resolve));
    active--;
    return {y:{data:[0,1]}};
  }};
  await Promise.all([a.clipReader(),a.clipReader()].map(async read=>{
    for(let i=0;i<4;i++)await read(R,i/30);
  }));
  assert.equal(peak,1);
});
test('single thread on non-isolated pages and label mismatch in either load order',async()=>{
  const a=load();
  a.ort.InferenceSession={create:async()=>({inputNames:['x'],outputNames:['y'],run:async()=>({y:{dims:[1,2],data:[1,2]}})})};
  const labels=text=>a.loadOnnxLabelsFile({text:async()=>text});
  await labels('["A"]');
  await a.loadOnnxModelFile({arrayBuffer:async()=>new ArrayBuffer(2)});
  assert.equal(a.ort.env.wasm.numThreads,1);
  assert.equal(a.state.onnxExpectedClasses,2);
  assert.equal(a.state.onnxLabels.length,0);
  await labels('["A","B"]');
  await labels('["A"]');
  assert.equal(a.state.onnxLabels.length,2);
});
test('motion uses time and palm scale, DTW rows reset between calls',()=>{
  const a=load(),engine=a.makeEngine(a.state);
  for(const scale of [.05,.2]){
    const trail=[0,1,0,1,2].map((v,i)=>({x:v*scale,y:i*scale,ms:i*100,scale}));
    assert.ok(engine.detectJTrajectory(trail));
    assert.ok(engine.detectZTrajectory(trail));
    assert.ok(!engine.detectZTrajectory(trail.map(p=>({...p,ms:p.ms/10}))));
  }
  const z=new Float32Array(1536);
  assert.equal(engine.computeSequenceDTW(z,z.slice().fill(1)),1);
  assert.equal(engine.computeSequenceDTW(z,z),0);
});
test('frame waits for delayed callback and async inference, stop discards pending result',async()=>{
  const a=load();
  await a.initHolisticIfNeeded();
  for(let i=0;i<3;i++)a.track(R,900+i*30);
  let finish,done=false;
  a.state.onnxShape=[1,4,161];
  a.state.onnxSession={inputNames:['x'],outputNames:['y'],run:()=>new Promise(resolve=>{finish=resolve;})};
  const frame=a.processFrame(0).then(()=>{done=true;});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(done,false);
  a.state.holistic.callback(R);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(done,false);
  a.stopActiveStream();
  finish({y:{data:[1,2]}});
  await frame;
  assert.equal(a.state.candidateLabel,null);
  assert.equal(a.state.v6Buffer.length,0);
  assert.equal(a.state.observedAt,null);
  assert.equal(a.state.activeFrame,null);
});
test('UI references and pinned asset URLs agree with the page',()=>{
  const html=fs.readFileSync(new URL('../index.html',import.meta.url),'utf8');
  for(const [,id] of src.matchAll(/(?:getElementById|ui)\(['"]([\w-]+)['"]\)/g))
    assert.ok(html.includes('id="'+id+'"'),id);
  assert.ok(html.includes('holistic@0.5.1675471629/holistic.js'));
  assert.equal(src.split('holistic@0.5.1675471629/').length,3);
});

// v7.0.1 and v7.1. No hardware, downloaded weights or real signers.
test('lost callback times out at 3 s and old tracker cannot resolve a new frame',async()=>{
  let fire;
  const a=load(undefined,{setTimeout(fn,ms){assert.equal(ms,3000);fire=fn;}});
  await a.initHolisticIfNeeded();
  const old=a.state.holistic;
  const task=a.processFrame(0);
  fire();
  await assert.rejects(task,/timed out/);
  assert.equal(a.state.activeFrame,null);
  await a.initHolisticIfNeeded();
  const next=a.processFrame(0);
  old.callback(R);
  assert.equal(a.state.frameBuffer.length,0);
  a.state.holistic.callback(R);
  await next;
  assert.equal(a.state.frameBuffer.length,1);
});
test('stop releases even a stuck send and clears processing and hand locks',async()=>{
  const a=load();
  await a.initHolisticIfNeeded();
  a.state.holistic.send=()=>new Promise(()=>{});
  a.state.isProcessingFrame=true;
  a.state.wasDual=true;
  const frame=a.processFrame(0);
  a.stopActiveStream();
  await frame;
  assert.equal(a.state.isProcessingFrame,false);
  assert.equal(a.state.wasDual,false);
  assert.equal(a.state.activeFrame,null);
});
test('all nose and fingertip histories discard future samples, null observation never locks',()=>{
  const a=load();
  assert.equal(a.state.wasDual,false);
  Object.assign(a.state,{wasDual:true,side:'L',observedAt:null});
  assert.ok(!a.track(R,20).occluded);
  for(const ms of [200,240,30])a.track({...R,...face()},ms);
  for(const arr of [a.state.indexTrail,a.state.pinkyTrail,a.state.nmm.noseXHistory,a.state.nmm.noseYHistory]){
    assert.equal(arr.length,1);
    assert.equal(arr[0].ms,30);
  }
});
test('equal-width model replacement clears old labels and requests WASM only',async()=>{
  const a=load();
  const providers=[];
  a.ort.InferenceSession={create:async(_,opts)=>{
    providers.push(...opts.executionProviders);
    return {inputNames:['x'],outputNames:['y'],run:async()=>({y:{dims:[1,2],data:[1,2]}})};
  }};
  const file={arrayBuffer:async()=>new ArrayBuffer(1)};
  await a.loadOnnxModelFile(file);
  await a.loadOnnxLabelsFile({text:async()=>'["A","B"]'});
  assert.equal(a.state.onnxLabels.length,2);
  await a.loadOnnxModelFile(file);
  assert.equal(a.state.onnxLabels.length,0);
  assert.deepEqual(providers,['wasm','wasm']);
});
test('TF.js accuracy variants are finite or explicitly unavailable',()=>{
  const a=load();
  assert.equal(a.accuracyText({acc:0,accuracy:.8}),'0%');
  assert.equal(a.accuracyText({accuracy:.75}),'75%');
  for(const logs of [{},{acc:NaN},{accuracy:Infinity}])assert.equal(a.accuracyText(logs),'unavailable');
});
test('raw gloss locked and inline video primed even if play rejects',async()=>{
  const html=fs.readFileSync(new URL('../index.html',import.meta.url),'utf8');
  assert.match(html,/id="glossOutput"[^>]+contenteditable="false"/);
  assert.match(html,/id="clip"[^>]+webkit-playsinline/);
  for(const fails of [false,true]){
    const calls=[];
    await load().primeVideo({async play(){calls.push('play');if(fails)throw Error();},pause(){calls.push('pause');}});
    assert.deepEqual(calls,['play','pause']);
  }
});
test('20 Hz interpolation uses true timestamps, rejects gaps and short takes',()=>{
  const a=load();
  const samples=times=>times.map(ms=>({ms,feat:[ms]}));
  const frames=samples([0,100,250,400,500,650,800,900,1000,1150]);
  assert.deepEqual([...a.resampleSequence(frames,24,1)],Array.from({length:24},(_,i)=>i*50));
  assert.equal(a.resampleSequence(samples([0,151]),4,1),null);
  assert.equal(a.resampleSequence(frames.slice(1),24,1),null);
  assert.equal(a.resampleSequence(samples([0,150]),4,1).length,4);
});
test('rest, low score, close alternatives and high entropy are rejected',()=>{
  const a=load(),input=a.track(R,0);
  input.feat[49]=1.2;
  assert.equal(a.activePose(input,a.state.frameBuffer),false);
  input.feat[49]=.2;
  assert.equal(a.activePose(input,a.state.frameBuffer),true);
  for(const v of [[.7,.1,.1,.1],[.5,.49,.01],[.78,.22],[NaN]])assert.equal(a.uncertain(v),true);
  assert.equal(a.uncertain([.98,.02]),false);
  assert.ok(a.fitTemperature([{p:[.99,.01],y:1}])>1);
});
test('stratified split isolates validation and calibration, augmentation preserves flags',()=>{
  const a=load(),takes=Array.from({length:4},(_,i)=>new Float32Array(1536).fill(i+1));
  const split=a.splitTakes({A:{takes},B:{takes:takes.map(t=>t.slice())}},['A','B']);
  assert.equal(split.validation.length,2);
  assert.equal(split.calibration.length,2);
  assert.equal(split.train.length,8);
  assert.equal(split.validation[0].x,takes[3]);
  assert.equal(split.calibration[0].x,takes[2]);
  assert.ok(split.train.every(r=>r.x[60]<=2));
  assert.notEqual(split.train[1].x[3],takes[0][3]);
  assert.equal(takes[0][3],1);
  assert.throws(()=>a.splitTakes({A:{takes:[takes[0]]}},['A']));
});
test('held-out class precision, recall and macro F1 include missed classes',()=>{
  const m=load().metrics([{y:0,pred:0},{y:1,pred:0}],['A','B']);
  assert.equal(m.classes[0].precision,.5);
  assert.equal(m.classes[0].recall,1);
  assert.equal(m.classes[1].f1,0);
  assert.equal(m.macro,1/3);
});
test('mock TF.js trainer saves model metadata and restores model and labels',async()=>{
  let saved,metadata,fitSize;
  const model={inputs:[{shape:[null,24,64]}],outputs:[{shape:[null,2]}],add(){},compile(){},
    async fit(x){fitSize=x.shape[0];},predict(x){return {dataSync:()=>x.values[0]===1?[.99,.01]:[.01,.99]};},
    setUserDefinedMetadata(m){metadata=m;},getUserDefinedMetadata(){return metadata;},async save(path){saved=path;}};
  const tf={layers:{conv1d(){},dense(){},globalAveragePooling1d(){}},train:{adam(){}},
    tidy:fn=>fn(),tensor3d:(values,shape)=>({values,shape,dispose(){}}),tensor1d(){},oneHot:()=>({dispose(){}}),
    sequential:()=>model,io:{listModels:async()=>({[saved]:{}})},loadLayersModel:async id=>id===saved?model:null};
  const a=load(undefined,{tf});
  for(const [label,n] of [['A',1],['B',2]])a.state.customSigns[label]={takes:Array.from({length:3},()=>new Float32Array(1536).fill(n))};
  await a.trainTfjsModel();
  assert.equal(fitSize,4);
  assert.equal(saved,'indexeddb://asl-personal-v1');
  assert.equal(metadata.report.n,2);
  const b=load(undefined,{tf});
  await b.restorePersonal();
  assert.equal(b.state.tfModel,model);
  assert.deepEqual([...b.state.tfLabels],['A','B']);
});
test('worker backlog retains only latest waiting frame',async()=>{
  const seen=[];
  let release;
  const send=load().latestQueue(async x=>{seen.push(x);if(x===1)await new Promise(r=>{release=r;});return x;});
  const first=send(1),middle=send(2),last=send(3);
  await assert.rejects(middle,/Superseded/);
  release();
  assert.deepEqual(await Promise.all([first,last]),[1,3]);
  assert.deepEqual(seen,[1,3]);
});
test('inline worker executes real DTW code and mock ORT without transferring frames off device',async()=>{
  let code,provider;
  class Worker {
    constructor(){
      const self={postMessage:data=>this.onmessage({data})};
      this.scope=self;
      const ort={env:{wasm:{}},Tensor:class{},InferenceSession:{async create(buf,opts){
        provider=opts.executionProviders[0];
        return {inputNames:['x'],outputNames:['y'],run:async()=>({y:{data:[1,2],dims:[1,2]}})};
      }}};
      vm.runInNewContext(code,{self,importScripts(){},ort});
    }
    postMessage(data){this.scope.onmessage({data});}
    terminate(){}
  }
  const a=load(undefined,{Worker,Blob:class{constructor(parts){code=parts.join('');}},URL:{createObjectURL(){return 'blob:mock';},revokeObjectURL(){}}});
  const flat=new Float32Array(1536);
  const scores=await a.templateMatches(flat,{HELP:{takes:[flat]}});
  assert.equal(scores[0].score,.99);
  const session=await a.openModel(new ArrayBuffer(1));
  assert.equal(provider,'wasm');
  assert.equal((await session.run({x:{data:flat,dims:[1,24,64]}})).y.data[1],2);
  session.release();
});
test('Letters mode sends canonical 20 Hz hand sequence through CTC and preserves double letters',async()=>{
  const a=load(),calls=[];
  Object.assign(a.state,{recognitionMode:'LETTERS',onnxShape:[1,4,63],onnxLabels:['_','L'],
    onnxSession:{inputNames:['x'],outputNames:['y'],run:async({x})=>{
      calls.push(x);
      return {y:{dims:[1,3,2],data:[0,10,10,0,0,10]}};
    }}});
  const read=a.clipReader();
  let row;
  for(let i=0;i<4;i++)row=await read(L,i*.05);
  assert.equal(calls.length,1);
  assert.equal(calls[0].data.length,252);
  assert.ok(calls[0].data[3]<0);
  assert.equal(row.label,'LL');
});

function labHarness(confirm=()=>true){
  const elements={};
  function element(){
    return {focus(){},style:{},classList:{add(){},remove(){},toggle(){}},value:'',textContent:'',children:[],
      get valueAsNumber(){return this.value===''?NaN:Number(this.value);},
      append(...btn){this.children.push(...btn);},replaceChildren(){this.children=[];},
      setAttribute(){},querySelectorAll(){return [];},getContext(){return {clearRect(){}};}};
  }
  const document={createElement:element,getElementById:id=>elements[id]??=element()};
  const order=[];
  class Holistic{
    setOptions(opts){order.push(opts.modelComplexity);}
    onResults(fn){this.callback=fn;}
    async send(){this.callback(R);}
  }
  const a=load(undefined,{window:{innerWidth:1200,confirm},document,Holistic,console:{warn(){}}});
  a.setupLab();
  const video=elements.clip;
  Object.assign(video,{duration:2,readyState:2,async play(){order.push('play');},pause(){order.push('pause');}});
  let time=0;
  Object.defineProperty(video,'currentTime',{get(){return time;},set(t){time=t;this.onseeked?.();}});
  document.getElementById('rate').value='12';document.getElementById('signName');document.getElementById('captionInput');
  elements.cancelScan.disabled=true;
  return {a,e:elements,order};
}

test('Video Lab keyboard, trim boundaries, inline prime, candidate markers and training take',async()=>{
  const {a,e,order}=labHarness();
  const v=e.clip;
  e.reviewTools.onkeydown({key:'ArrowRight',preventDefault(){}});
  assert.equal(v.currentTime,1/12);
  e.reviewTools.onkeydown({key:'ArrowLeft',preventDefault(){}});
  e.prevFrame.onclick();
  assert.equal(v.currentTime,0);
  assert.equal(a.stepTime(2,1,12,2),2);
  Object.assign(a.state,{liteMode:true,recognitionMode:'LETTERS',onnxShape:[1,4,63],onnxLabels:['_','L'],
    onnxSession:{inputNames:['x'],outputNames:['y'],run:async()=>({y:{dims:[1,1,2],data:[0,10]}})}});
  await e.scan.onclick();
  assert.deepEqual(order.slice(-3),['play','pause',0]);
  assert.equal(e.timeline.children.length,1,e.report.textContent);
  e.timeline.children[0].onclick();
  assert.ok(e.toSec.valueAsNumber>e.fromSec.valueAsNumber);
  v.currentTime=0;e.trimStart.onclick();v.currentTime=2;e.trimEnd.onclick();
  e.playTrim.onclick();
  assert.equal(v.currentTime,0);
  e.signName.value="DON'T";
  await e.learn.onclick();
  assert.equal(a.state.customSigns["DON'T"].takes[0].length,1536);
  e.rate.value='6';
  await e.scan.onclick();
  await e.learn.onclick();
  assert.equal(a.state.customSigns["DON'T"].takes.length,1);
});
test('live recording waits for complete elapsed window and restarts across missing samples',async()=>{
  let time=0;
  const a=load(()=>time,{console:{warn(){}}});
  Object.assign(a.state,{isRecordingTake:true,recordLabel:'GO'});
  for(time=0;time<=500;time+=20)await a.onHolisticResults(R);
  assert.equal(a.state.isRecordingTake,true);
  for(time=800;time<=1950;time+=50)await a.onHolisticResults(R);
  assert.equal(a.state.recordedFrames[0].ms,800);
  assert.equal(a.state.customSigns.GO.takes[0].length,1536);
});
test('unresolved hand gaps do not produce partial observations in 161-channel input',()=>{
  const a=load();
  const frames=[{ms:0,f:new Float32Array(161).fill(1)},{ms:100,f:new Float32Array(161)}];
  const result=a.resampleSequence(frames,3,161,'f');
  assert.equal(result[161+153],0);
  assert.equal(result[161+90],0);
  for(const input of [R,{},R])a.track(input,0);
  assert.ok(a.state.v6Buffer.every(row=>row.f.every(Number.isFinite)));
});
test('speech tools refuse remote voices and recognition without local processing',()=>{
  let spoken=0,heard=0;
  const window={innerWidth:1200,speechSynthesis:{getVoices:()=>[{lang:'en-US',localService:false}],speak(){spoken++;}},
    SpeechRecognition:class {start(){heard++;}}};
  const a=load(undefined,{window});
  a.speakText('private text');
  a.togglePartnerMic();
  assert.equal(spoken+heard,0);
  window.SpeechRecognition=class {processLocally=false;start(){assert.equal(this.processLocally,true);heard++;}};
  a.togglePartnerMic();
  assert.equal(heard,1);
});

// v7.1.1 runtime regressions
test('superseded frame preserves a pending dwell and its start time',async()=>{
  const a=load(()=>150);
  Object.assign(a.state,{onnxShape:[1,4,161],onnxSession:{inputNames:['x'],outputNames:['y'],
    run:async()=>{throw Error('Superseded frame');}}});
  for(const t of [0,50,100])a.track(R,t);
  Object.assign(a.state,{candidateLabel:'HELP',candidateStartTime:50,fsmState:'DETECTING'});
  await a.onHolisticResults(R);
  assert.equal(a.state.candidateLabel,'HELP');
  assert.equal(a.state.candidateStartTime,50);
  assert.equal(a.state.fsmState,'DETECTING');
});
test('relative CTC beam mass survives low absolute probability and extreme log shifts',()=>{
  const a=load();
  const mass=x=>a.relativeBeamMass([x,x-5,x-9].map(logProb=>({logProb})));
  for(const lp of [24*Math.log(.4),-1000]){
    assert.ok(mass(lp)[0]>.99);
    assert.ok(Math.abs(mass(lp)[0]-mass(0)[0])<1e-10);
  }
});
test('uncertain personal classifier preserves AUTO heuristic and close cue above rejection margin',async()=>{
  const tf={tidy:fn=>fn(),tensor3d:()=>({})};
  const a=load(undefined,{tf}),engine=a.makeEngine(a.state);
  const h=hand();
  h[4]={x:.9,y:.4,z:0};
  for(const i of [8,12,16,20])h[i]={x:.5,y:.29,z:0};
  let input;
  for(let i=0;i<24;i++)input=a.track({rightHandLandmarks:h},i*50);
  input.bodyZone='Forehead';
  let calls=0;
  Object.assign(a.state,{tfLabels:['ONE','TWO'],tfModel:{predict(){calls++;return {dataSync:()=>[.5,.5]};}}});
  const result=await engine.classifyWithModelsAndRules(input);
  assert.equal(calls,1);
  assert.equal(result?.label,'HELLO');
  const flat=a.flattenFrameBuffer(a.state.frameBuffer.map(row=>row.feat));
  a.state.customSigns.OTHER={takes:[flat.map(x=>x+.21)]};
  const close=await engine.classifyWithModelsAndRules(input);
  assert.ok(close?.margin>=.15&&close.margin<.22);
  assert.ok(close.uncertainFlags.includes('CLOSE_ALTERNATIVE'));
});
test('palm width alone cannot activate a collapsed fingertip pose',()=>{
  const a=load(),h=hand();
  for(const [tip,mcp] of [[4,2],[8,5],[12,9],[16,13],[20,17]])h[tip]=h[mcp];
  const input=a.track({rightHandLandmarks:h},0);
  assert.equal(a.activePose(input,a.state.frameBuffer),false);
});
test('late send rejection after watchdog is consumed',async()=>{
  let reject,fire;
  const a=load(undefined,{setTimeout(fn){fire=fn;}});
  await a.initHolisticIfNeeded();
  a.state.holistic.send=()=>new Promise((_,r)=>{reject=r;});
  const task=a.processFrame(0);
  fire();
  await assert.rejects(task,/timed out/);
  reject(Error('late send'));
  await new Promise(r=>setImmediate(r));
  assert.equal(a.state.activeFrame,null);
});
test('voice list change warms only local English speech before the first tap',()=>{
  let voices=[],count=0,spoken;
  const speechSynthesis={getVoices(){count++;return voices;},cancel(){},speak(u){spoken=u.voice;}};
  const a=load(undefined,{window:{innerWidth:1200,speechSynthesis},SpeechSynthesisUtterance:class {}});
  voices=[{localService:false,lang:'en-US'},{localService:true,lang:'en-CA'}];
  speechSynthesis.onvoiceschanged();
  a.speakText('test');
  assert.equal(count,2);
  assert.equal(spoken,voices[1]);
});

// v7.2 rolling CTC
test('129 channels use post-resampling deltas, normalized palm cross product and safe zeros',()=>{
  const a=load(),xyz=new Float32Array(126);
  xyz[15]=.5;xyz[52]=.25;xyz[63+15]=1;
  const x=a.handFeatures129(xyz);
  assert.equal(x.length,258);
  assert.equal(x[63+15],0);
  assert.equal(x[128],1);
  assert.equal(x[129+63+15],.5);
  assert.equal(x[257],0);
  assert.deepEqual([...a.modelShape('129',24)],[1,24,129]);
  assert.throws(()=>a.modelShape('129',3));
});
test('local agreement waits, emits only new letters, and keeps blank-separated repeats',()=>{
  const a=load(),s={};
  function emit(end,...tokens){
    return a.agreeLetters(s,tokens.map(([ch,start,stop])=>({ch,lo:(start-end+400)/400,hi:(stop-end+400)/400})),end,400);
  }
  assert.equal(emit(400,['A',50,150],['L',200,310]),'');
  assert.equal(emit(450,['A',50,150],['L',200,310],['L',350,410]),'AL');
  assert.equal(emit(550,['L',200,310],['L',350,410],['X',480,510]),'L');
  assert.equal(emit(600,['L',200,310],['L',350,410],['O',480,510]),'');
  assert.equal(emit(650,['L',250,310],['L',350,410],['O',480,510]),'O');
  assert.equal(emit(700,['L',300,310],['L',350,410],['O',480,510]),'');
  assert.equal(emit(1500,['O',1200,1300]),'');
});
test('live 129 model commits stable letters once and preserves double L',async()=>{
  let t=0,calls=0;
  const a=load(()=>t);
  Object.assign(a.state,{recognitionMode:'LETTERS',onnxShape:[1,6,129],onnxLabels:['_','L'],
    onnxSession:{inputNames:['x'],outputNames:['y'],run:async({x})=>{
      assert.equal(x.data.length,774);
      const ids=[0,1,1,0,1,1,1,1,1,1].slice(calls,calls+6);
      calls++;
      return {y:{dims:[1,6,2],data:ids.flatMap(id=>id?[0,15]:[15,0])}};
    }}});
  for(t=0;t<=450;t+=50){
    await a.onHolisticResults(R);
    if(t<=250)assert.equal(a.state.glossTokens.length,0);
  }
  assert.equal(calls,5);
  assert.equal(a.state.glossTokens[0]?.text,'LL');
});
test('optional prefix trie softly ranks built-in and personal words without forcing OOV',()=>{
  const a=load();
  a.state.customDictionary.add('ZEBRA');
  const trie=a.lexiconTrie([...a.BASE_DICTIONARY,...a.state.customDictionary]);
  assert.ok(a.prefixBonus('HE',trie)>0);
  assert.ok(a.prefixBonus('HI ZE',trie)>0);
  const decode=(row,lex)=>a.ctcPrefixBeamDecode([row],['_','X','Z'],{trie:lex})[0].text;
  assert.equal(decode([-8,0,-.2]),'X');
  assert.equal(decode([-8,0,-.2],trie),'Z');
  assert.equal(decode([-8,0,-4],trie),'X');
});

import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import os from 'node:os';
import path from 'node:path';
const root=fileURLToPath(new URL('../',import.meta.url));
function python(args,input=''){
  const run=spawnSync('python3',args,{input,cwd:root,encoding:'utf8',timeout:120000});
  assert.equal(run.status,0,run.error?.message||run.stderr);
  return run.stdout;
}
function hasPython(modules){
  return spawnSync('python3',['-c','import importlib.util as u;assert all(u.find_spec(x) for x in '+JSON.stringify(modules)+')']).status===0;
}
test('Python and browser agree on 20 Hz left-hand position, delta and palm channels',t=>{
  if(!hasPython(['numpy']))return t.skip('Python NumPy unavailable');
  const a=load(),ms=[0,45,100,150];
  const hands=ms.map(time=>hand().map((p,i)=>({...p,z:i*i*.0002,x:p.x+time*i*.00002})));
  const stream=hands.map((h,i)=>({ms:ms[i],hand:a.canonicalizeFingerspellingHand(h,'L')}));
  const js=a.handFeatures129(a.resampleSequence(stream,4,63,'hand'));
  const py=JSON.parse(python(['-c',`
import json,sys
from training.train_fingerspelling_ctc import features
ms,hands=json.load(sys.stdin)
print(json.dumps(features(ms,hands,"L").flatten().tolist()))
try: features([0,45,200,250],hands,"L")
except ValueError: pass
else: raise AssertionError("gap accepted")
`],JSON.stringify([ms,hands.map(h=>h.map(p=>[p.x,p.y,p.z]))])));
  assert.equal(py.length,js.length);
  assert.ok(py.every((v,i)=>Math.abs(v-js[i])<1e-5));
});
test('FSboard manifest rejects signer leakage and accounts for exclusions before held-out CER',t=>{
  if(!hasPython(['numpy']))return t.skip('Python NumPy unavailable');
  python(['-c',`
from training.train_fingerspelling_ctc import *
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    csvfile=base/'input.csv'
    rows='split,signer,hand,path,text\\ntrain,A,L,1.mp4,AB\\nval,B,R,2.mp4,CD\\ntest,C,L,3.mp4,LL\\ntest,C,L,4.mp4,A2\\n'
    csvfile.write_text(rows.replace('val,B','val,a'))
    try: manifest(csvfile,allow_other=True)
    except ValueError as e: assert 'leakage' in str(e)
    else: raise AssertionError("signer leaked")
    csvfile.write_text(rows)
    prepare(csvfile,base/'out',lambda file,side:(np.arange(8)*50,np.ones((8,21,3))))
    assert 'outside alphabet' in (base/'out/excluded.csv').read_text()
    assert len(manifest(base/'out/data.csv')['test'])==1
    assert edit_distance('HELLO','HELO')==1
    assert greedy(np.eye(28)[[12,12,0,12]])==[12,12]
`]);
});
test('synthetic Python training, validation temperature, float and quantized dynamic ONNX and test CER',t=>{
  if(!hasPython(['numpy','torch','onnx','onnxruntime']))return t.skip('Install training dependencies for export test');
  const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'asl-ctc-'));
  try{
    python(['-c',`
import numpy as np,sys
from pathlib import Path
d=Path(sys.argv[1])
rng=np.random.default_rng(72)
with open(d/'data.csv','w') as f:
 print('split,signer,hand,path,text',file=f)
 for i,split in enumerate(['train','train','train','val','test','test']):
  np.savez(d/f'{i}.npz',ms=np.arange(32+i*4)*40.,xyz=rng.uniform(.1,.7,(32+i*4,21,3)))
  print(split,i,'L' if i%2 else 'R',f'{i}.npz',['HELLO','AB','BA','GO','LL','A B'][i],sep=',',file=f)
`,tmp]);
    python(['training/train_fingerspelling_ctc.py',path.join(tmp,'data.csv'),'--out',tmp,'--epochs','1','--batch','2']);
    const read=name=>JSON.parse(fs.readFileSync(path.join(tmp,name),'utf8'));
    assert.equal(read('labels.json').join(''),'_ABCDEFGHIJKLMNOPQRSTUVWXYZ ');
    const report=read('metrics.json');
    assert.equal(Math.min(...Object.values(report.validation_ctc_sum)),
      Object.entries(report.validation_ctc_sum).find(([temp])=>+temp===report.temperature)[1]);
    for(const file of ['ctc.onnx','ctc.int8.onnx']){
      const result=report.held_out[file];
      assert.equal(result.characters,5);
      assert.equal(result.greedy_cer,result.edits/5);
    }
  }finally{fs.rmSync(tmp,{recursive:true,force:true});}
});

test('A–Z keyboard and practice pool include every letter, including motion J and Z',()=>{
  const a=load();
  a.state.recognitionMode='LETTERS';
  assert.equal(a.getPracticePool().join(''),'ABCDEFGHIJKLMNOPQRSTUVWXYZ');
  for(const c of a.LETTERS)a.commitSignToken(c,'LETTER');
  assert.equal(a.state.glossTokens[0].text,a.LETTERS);
});
test('word bank, free text, long gloss and phrase-level cue corrections stay separate',()=>{
  const a=load();
  assert.ok(a.bankWords('','').length>=800);
  assert.ok(a.bankWords('Deaf life','interp').includes('INTERPRETER'));
  a.addGloss('Pramesh visit Kathmandu tomorrow');
  a.editCueRange(2,4,['browRaise','headNod']);
  assert.equal(a.expressionText(a.state.glossTokens),'PRAMESH [Brows raised + Head nod] (VISIT KATHMANDU TOMORROW)');
  a.undoLastAction();
  assert.equal(a.expressionText(a.state.glossTokens),'PRAMESH VISIT KATHMANDU TOMORROW');
  a.addGloss('UNLISTED '.repeat(600));
  assert.equal(a.state.glossTokens.length,604);
  assert.equal(a.state.glossTokens.at(-1).text,'UNLISTED');
});
test('eye and mouth cues clear on loss, carry through gloss and never imply negation',()=>{
  const a=load(),n=a.state.nmm;
  const f=face().faceLandmarks;
  for(const [idx,x,y] of [[13,.5,.31],[14,.5,.36],[61,.47,.31],[291,.53,.31],
    [33,.42,.26],[133,.46,.26],[362,.54,.26],[263,.58,.26],[145,.45,.28],[386,.55,.26],[374,.55,.28]])f[idx]={x,y};
  a.measureFace(f,n);
  assert.ok(n.eyeWide&&n.mouthOpen&&n.lipRound);
  n.headShake=true;
  a.commitSignToken('SCHOOL');
  assert.equal(a.state.glossTokens[0].text,'SCHOOL');
  assert.match(a.expressionText(a.state.glossTokens),/Head shake/);
  a.track({},300);
  assert.equal(a.cuesOf(n).length,0);
});
test('My signs restricts matching to personal examples and Video Lab exports expression observations',async()=>{
  const a=load();
  a.state.recognitionMode='PERSONAL';
  const read=a.clipReader();
  await read(face(),0);
  const row=await read(face(.5,.05),.05);
  assert.ok(row.expressions.includes('browRaise'));
  assert.equal((await read(R,.1)).label,undefined);
  a.state.customSigns.MEETING={takes:[]};
  assert.deepEqual([...a.getPracticePool()],['MEETING']);
});

// Geometric fixtures test reachable branches, never signer accuracy.
test('every A–Z camera proposal is reachable on synthetic landmarks, J and Z require motion',()=>{
  const a=load(),engine=a.makeEngine(a.state);
  function shape(c){
    const h=Array.from({length:21},()=>({x:0,y:0,z:0}));
    const set=(k,x,y,z=0)=>h[k]={x,y,z};
    for(const [j,t] of [8,12,16,20].entries()){
      const x=(j-1)*.25;
      set(t-3,x,-1);set(t-2,x,-1.1);set(t,x,-.8);
    }
    set(4,.05,-.3);
    const up={B:4,W:3,H:2,K:2,P:2,R:2,U:2,V:2,D:1,G:1,L:1,Q:1,Z:1};
    for(let j=0;j<(up[c]||0);j++)set(8+4*j,(j-1)*.25,-2);
    if('AIJY'.includes(c)&&c!=='A')set(20,.5,-2);
    if('ALY'.includes(c))set(4,-1.1,-1);
    if('GH'.includes(c))set(8,-1.2,-1);
    if('QP'.includes(c))set(8,-.25,1.6);
    if('VK'.includes(c))set(8,-.6,-2);
    if(c==='K')set(4,-.1,-1.2);
    if(c==='R')set(8,.18,-2);
    if(c==='X'){set(6,-.25,-1.7);set(8,-.25,-1.38);}
    if(c==='C'){set(6,-.25,-1.2);set(8,-.25,-.55);set(12,0,-.6);set(4,.4,-.3);}
    if(c==='E')set(4,0,-.8);
    if(c==='O'){set(8,-.25,-.5);set(4,-.25,-.5);}
    if(c==='F'){for(const t of [12,16,20])set(t,h[t].x,-2);set(4,-.25,-.8);}
    if('TNM'.includes(c))set(4,({T:-.1,N:.1,M:.36})[c],-.42,.1);
    return h;
  }
  const motion=[0,1,0,1].map((x,i)=>({x,y:i,scale:1,ms:i*100}));
  for(const c of a.LETTERS){
    const h=shape(c);
    assert.equal(engine.alphabetProposal(h,c==='Z'?motion:[],c==='J'?motion:[]),c,c);
    if(c==='Z'||c==='J')assert.notEqual(engine.alphabetProposal(h,[],[]),c);
  }
});
test('face-relative word candidates require real face anchors in the input',()=>{
  const a=load(),{anchoredWord}=a.makeEngine(a.state);
  const h=hand(),f=face().faceLandmarks;
  for(const i of [8,12,16,20])h[i]={x:.4+(i-8)*.016,y:.21,z:0};
  h[4]=f[152];
  assert.equal(anchoredWord(h,null),null);
  assert.equal(anchoredWord(h,f),'MOTHER');
  h[4]=f[10];
  assert.equal(anchoredWord(h,f),'FATHER');
  h[20]=h[0];h[8]=f[152];
  assert.equal(anchoredWord(h,f),'WATER');
  h[12]=h[16]=h[0];h[8]=f[10];
  assert.equal(anchoredWord(h,f),'THINK');
  f[13]={x:.51,y:.35,z:0};
  for(const i of [4,8,12,16,20])h[i]=f[13];
  assert.equal(anchoredWord(h,f),'EAT');
});

test('v8 spelling preserves repeats and supports all 26 letters',()=>{
  const a=load();
  assert.equal(a.practiceSteps(a.LETTERS).map(s=>s[0]).join(''),a.LETTERS);
  assert.equal(a.practiceSteps("Book-Jazz").map(s=>s[0]).join(''),'BOOKJAZZ');
  assert.equal(a.practiceSteps('123').length,0);
  assert.equal(a.cueMatch(['Z','letter'],{},'J'),false);
  assert.equal(a.cueMatch(['J','letter'],{},'J'),true);
});
test('v8 practice keeps expression spans separate and requires visible face',()=>{
  const a=load(),steps=a.lessons[4][2];
  assert.equal(a.expressionText(a.lessonTokens(steps)),'[Brows raised] (TOMORROW) [Brows lowered] (TIME WHAT)');
  assert.equal(a.cueMatch(steps[0],{browRaise:true}),false);
  assert.equal(a.cueMatch(steps[0],{browRaise:true,faceVisible:true}),true);
  assert.equal(a.cueMatch(steps[1],{browRaise:true,faceVisible:true}),false);
  assert.equal(a.state.glossTokens.length,0);
});
test('v8 neutral face uses valid samples and resists outliers, resets on stop',()=>{
  const a=load(),n=a.state.nmm;
  assert.equal(a.startCalibration(n),false);
  n.faceVisible=true;
  assert.ok(a.startCalibration(n));
  a.sampleFace(n,.2,null);
  a.sampleFace(n,1,1);
  for(let i=0;i<11;i++)a.sampleFace(n,.2,.3);
  assert.equal(n.base,.2);
  assert.equal(n.eyeBase,.3);
  a.stopActiveStream();
  assert.equal(a.state.nmm.eyeBase,undefined);
});
test('v8 search includes the new categories and removes duplicates',()=>{
  const a=load(),words=a.bankWords('','');
  assert.ok(words.length>1000);
  assert.equal(new Set(words).size,words.length);
  assert.ok(a.bankWords('Access & advocacy','tactile').includes('TACTILE'));
  assert.ok(a.bankWords('Campus life','wait').includes('WAITLIST'));
});

test('v8.1 expression intervals cross sign boundaries and split at tracking gaps',()=>{
  const a=load();
  const rows=Array.from({length:9},(_,i)=>({time:i/12,faceVisible:i!==4&&i!==5,
    label:i<2?'I':'GO',expressions:i===8?['browRaise','headShake']:['browRaise']}));
  const runs=a.expressionRuns(rows,12,.73);
  assert.equal(runs.length,3);
  assert.equal(runs[0].samples,4);
  assert.equal(runs[1].key,'faceGap');
  assert.equal(runs[2].end,.73);
  assert.equal(a.acceptedSequence([{start:1,gloss:'GO',decision:'keep'},{start:0,gloss:'I',decision:'keep'},
    {start:.5,gloss:'HELP',decision:'pending'},{start:2,gloss:'GO',decision:'keep'}]),'I GO GO');
});
test('v8.1 video face visibility and no stale facial cues after dropout',async()=>{
  const read=load().clipReader();
  assert.equal((await read(face(),0)).faceVisible,true);
  assert.ok((await read(face(.5,.05),.1)).expressions.includes('browRaise'));
  const missing=await read({},.2);
  assert.equal(missing.faceVisible,false);
  assert.equal(missing.expressions.length,0);
});
test('v8.1 manual review supports missed signs, editing, skipping, replay and reset',async()=>{
  const {e}=labHarness();
  await e.scan.onclick();
  assert.equal(e.sequenceReview.hidden,false);
  e.cueRuns.children[0].onclick();
  assert.equal(e.clip.playbackRate,.5);
  e.extraGloss.value='HELLO';e.toSec.value='3';e.insertGloss.onclick();
  assert.ok(e.insertStatus.textContent.includes('valid trim'));
  e.toSec.value='1';e.insertGloss.onclick();
  assert.equal(e.sequenceText.textContent,'HELLO');
  const [,cue,field,actions]=e.decisionList.children[0].children;
  assert.match(cue.textContent,/out of view/);
  field.value='HI';field.oninput();
  assert.equal(e.sequenceText.textContent,'No signs accepted yet.');
  actions.children[0].onclick();assert.equal(e.sequenceText.textContent,'HI');
  actions.children[1].onclick();assert.equal(e.sequenceText.textContent,'No signs accepted yet.');
  await e.scan.onclick();assert.equal(e.extraGloss.value,'');
  assert.equal(e.sequenceText.textContent,'No signs accepted yet.');
});

test('v8.2 WebVTT sorts cues, normalizes pasted text, escapes markup and rejects invalid time',()=>{
  const {makeCaption,captionFile}=load();
  const late=makeCaption(59.999,60,60,' A & B --> <i>\n\n C ',[],null);
  const early=makeCaption(0,.5,60,'HI',[late],null);
  assert.equal(captionFile([late,early]),'WEBVTT\n\n00:00:00.000 --> 00:00:00.500\nHI\n\n00:00:59.999 --> 00:01:00.000\nA &amp; B --&gt; &lt;i&gt;\nC\n');
  for(const [from,to] of [[-1,.5],[0,61],[0,NaN],[NaN,1],[.1,.1001],[9,1]])
    assert.throws(()=>makeCaption(from,to,60,'A',[],null));
  assert.throws(()=>makeCaption(.3,1,60,'A',[early],null),/overlaps/);
  assert.throws(()=>makeCaption(.5,1,60,'  ',[early],null),/text/);
  assert.equal(makeCaption(.5,1,60,'A',[early],null).from,500);
  assert.equal(makeCaption(0,.6,60,'A',[early],early).to,600);
});

test('v8.2 write and replay without a model, revise, undo removal, and preserve captions on scan',async()=>{
  const {a,e}=labHarness(()=>false);
  const v=e.clip;
  v.onloadeddata();
  assert.equal(e.captionTools.disabled,false);
  v.currentTime=.5;e.trimStart.onclick();v.currentTime=1;e.trimEnd.onclick();
  e.captionInput.value='Hi';e.saveCaption.onclick();
  assert.equal(e.exportVtt.disabled,false);
  v.currentTime=.5;v.ontimeupdate();assert.equal(e.captionPreview.textContent,'Hi');
  v.currentTime=1;v.ontimeupdate();assert.equal(e.captionPreview.textContent,'');
  const actions=()=>e.captionItems.children[0].children[1].children;
  e.reviewSpeed.value='.25';actions()[0].onclick();assert.equal(v.playbackRate,.25);assert.equal(v.currentTime,.5);
  actions()[1].onclick();e.captionInput.value='Hello';e.saveCaption.onclick();
  assert.equal(e.captionPreview.textContent,'Hello');
  actions()[2].onclick();assert.equal(e.exportVtt.disabled,true);
  e.undoCaption.onclick();assert.equal(e.exportVtt.disabled,false);
  e.clipFile.files=[{}];e.clipFile.onchange();assert.equal(e.captionItems.children.length,1);
  await e.scan.onclick();assert.equal(e.captionItems.children.length,1);
  assert.equal(e.captionTools.disabled,false);
  assert.equal(e.captionItems.children[0].children[0].textContent,'Hello');
});

test('v8.2 protect pending caption text, preserve trim on replay and report decoding errors',()=>{
  const {e}=labHarness(()=>false);
  e.reviewSpeed.value='.75';e.clip.onloadeddata();assert.equal(e.clip.playbackRate,.75);
  e.clip.currentTime=0;e.trimStart.onclick();e.clip.currentTime=1;e.trimEnd.onclick();
  e.captionInput.value='First';e.saveCaption.onclick();e.captionInput.value='Work in progress';
  const controls=e.captionItems.children[0].children[1].children;
  e.fromSec.value='.25';controls[0].onclick();assert.equal(e.fromSec.value,'.25');
  controls[1].onclick();e.undoCaption.onclick();assert.equal(e.captionInput.value,'Work in progress');
  assert.equal(e.captionItems.children.length,1);
  e.clip.onerror();assert.equal(e.captionTools.disabled,true);assert.match(e.report.textContent,/Cannot decode/);
});
