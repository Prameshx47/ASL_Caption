import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const src=fs.readFileSync(new URL('../script.js',import.meta.url),'utf8');
function load(now=()=>1000){
  const el={value:"64",classList:{add(){},toggle(){},remove(){}},style:{},getContext:()=>({clearRect(){}})};
  const box={Holistic:class {setOptions(){} onResults(fn){this.callback=fn;} async send(){}},clearTimeout(){},setTimeout(){},ort:{env:{wasm:{}},Tensor:class {constructor(type,data,dims){Object.assign(this,{type,data,dims})}}},window:{innerWidth:1200},document:{getElementById:()=>el},performance:{now},console};
  const code=src.slice(0,src.indexOf('  // Boot')).replace("if(ui('lab'))setupLab();",'')
    .replace('drawHolisticSkeleton(ctx, canvas.width, canvas.height, results);','');
  vm.runInNewContext(code+'globalThis.api={processFrame,initHolisticIfNeeded,ort,makeEngine,stopActiveStream,exclusive,loadOnnxModelFile,loadOnnxLabelsFile,LABEL_REGEX,canonicalizeFingerspellingHand,ctcGreedyDecode,ctcPrefixBeamDecode,characterErrorRate,state,track,clipReader,segments,translateGlossToEnglish,wordError,flattenFrameBuffer,modelShape,onHolisticResults};})();',box);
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
