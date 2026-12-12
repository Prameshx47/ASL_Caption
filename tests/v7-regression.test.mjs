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
  vm.runInNewContext(code+'globalThis.api={speakText,togglePartnerMic,setupLab,scoreTemplates,workerChannel,openModel,templateMatches,splitTakes,metrics,evaluate,fitTemperature,savePersonal,restorePersonal,trainTfjsModel,latestQueue,resampleSequence,activePose,uncertain,distribution,decodeCTC,stepTime,primeVideo,accuracyText,processFrame,initHolisticIfNeeded,ort,makeEngine,stopActiveStream,exclusive,loadOnnxModelFile,loadOnnxLabelsFile,LABEL_REGEX,canonicalizeFingerspellingHand,ctcGreedyDecode,ctcPrefixBeamDecode,characterErrorRate,state,track,clipReader,segments,translateGlossToEnglish,wordError,flattenFrameBuffer,modelShape,onHolisticResults};})();',box);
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

function labHarness(){
  const elements={};
  function element(){
    return {style:{},classList:{add(){},remove(){},toggle(){}},value:'',textContent:'',children:[],
      get valueAsNumber(){return this.value===''?NaN:Number(this.value);},
      append(btn){this.children.push(btn);},replaceChildren(){this.children=[];},
      setAttribute(){},querySelectorAll(){return [];},getContext(){return {clearRect(){}};}};
  }
  const document={createElement:element,getElementById:id=>elements[id]??=element()};
  const order=[];
  class Holistic{
    setOptions(opts){order.push(opts.modelComplexity);}
    onResults(fn){this.callback=fn;}
    async send(){this.callback(R);}
  }
  const a=load(undefined,{document,Holistic,console:{warn(){}}});
  a.setupLab();
  const video=elements.clip;
  Object.assign(video,{duration:2,readyState:2,async play(){order.push('play');},pause(){order.push('pause');}});
  let time=0;
  Object.defineProperty(video,'currentTime',{get(){return time;},set(t){time=t;this.onseeked?.();}});
  document.getElementById('rate').value='12';document.getElementById('signName');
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
