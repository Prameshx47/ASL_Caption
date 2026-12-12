import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const src=fs.readFileSync(new URL('../script.js',import.meta.url),'utf8');
function load(){
  const el={classList:{add(){},toggle(){},remove(){}},style:{},getContext:()=>({clearRect(){}})};
  const box={ort:{Tensor:class {constructor(type,data,dims){Object.assign(this,{type,data,dims})}}},window:{innerWidth:1200},document:{getElementById:()=>el},performance:{now:()=>1000},console};
  const code=src.slice(0,src.indexOf('  // Boot')).replace("if(ui('lab'))setupLab();",'')
    .replace('drawHolisticSkeleton(ctx, canvas.width, canvas.height, results);','');
  vm.runInNewContext(code+'globalThis.api={state,track,clipReader,segments,translateGlossToEnglish,wordError,flattenFrameBuffer,modelShape,onHolisticResults};})();',box);
  return box.api;
}
const hand=(x=.5)=>Array.from({length:21},(_,i)=>({x:x+i*.003,y:.5-i*.003,z:0}));
const R={rightHandLandmarks:hand()}, L={leftHandLandmarks:hand()};
const face=(x=.5,d=.028)=>({faceLandmarks:{10:{x:.5,y:.2},152:{x:.5,y:.4},1:{x,y:.3},159:{x:.45,y:.26},105:{x:.45,y:.26-d}}});
test('gap bounded by observations, separated by side and time',async()=>{
  const read=load().clipReader(), rows=[];
  for(const [r,t] of [[{},0],[R,.01],[{},.04],[R,.12],[{},.15],[L,.19],[{},.30],[L,.4],[{},.42]])rows.push(await read(r,t));
  assert.deepEqual(rows.map(r=>r.rightMask),[0,1,.5,1,0,0,0,0,0]);
  assert.equal(rows[2].rawRightObserved,false);
  assert.equal(rows[2].hands,0);
  assert.equal(rows[6].leftMask,0);
  assert.equal(rows[8].leftMask,0);
  assert.ok(!JSON.stringify(rows).includes('feature'));
});
test('calibration and face loss',()=>{
  const {track,state}=load();
  track(face(),0);assert.equal(track(face(.5,.042),33).frame.f[155],1);
  track({},40);assert.equal(state.nmm.browRaise,false);
});
for(const fps of [6,60])test('head motion at '+fps+' fps',()=>{
  const {track,state}=load();
  for(let i=0;i<=Math.floor(.74*fps);i++)track(face(.5+.02*Math.cos(6*Math.PI*i/fps)),i*1000/fps);
  assert.equal(state.nmm.headShake,true);
  track(face(),2000);assert.equal(state.nmm.headShake,false);
});
test('legacy shapes, phrase boundaries, WER',()=>{
  const a=load();
  assert.equal(a.translateGlossToEnglish('TOMORROW WORK I GO.'),'I am going to work tomorrow.');
  assert.equal(a.translateGlossToEnglish('HOME I GO.'),'I am going home.');
  assert.equal(a.wordError('abc def','abc def'),0);
  assert.equal(a.flattenFrameBuffer([new Float32Array(64)]).length,1536);
  assert.equal(a.modelShape('161',48)[1],48);
  assert.throws(()=>a.modelShape('161',0));
});
test('no match cancels dwell with visible hands',async()=>{
  const a=load();
  Object.assign(a.state,{recognitionMode:'NUMBERS',candidateLabel:'1',candidateStartTime:1});
  await a.onHolisticResults({rightHandLandmarks:hand().map((p,i)=>({...p,x:i===4?.1:p.x,y:.5}))});
  assert.equal(a.state.candidateStartTime,0);
  assert.equal(a.state.candidateLabel,null);
});
test('wrist velocity and independent channels',()=>{
  const {track}=load();
  const pose=x=>Array.from({length:33},(_,i)=>({x:i===15?x:.5,y:.3,z:0}));
  track({poseLandmarks:pose(.2)},0);
  const {frame}=track({...R,poseLandmarks:pose(.3)},50);
  assert.ok(frame.speed>0);assert.equal(frame.f.length,161);
  assert.equal(frame.f[153],0);assert.equal(frame.f[154],1);
});
for(const [steps,width] of [[24,64],[4,161]])test('mock classifier input '+width,async()=>{
  const a=load(),calls=[];
  a.state.onnxShape=[1,steps,width];
  a.state.onnxSession={inputNames:['x'],outputNames:['y'],run:async({x})=>{
    calls.push(x);return {y:{data:[0,1]}};
  }};
  const read=a.clipReader();
  for(let i=0;i<(width===64?12:4);i++)await read(R,i/30);
  assert.equal(calls.length,1);
  assert.equal(calls[0].data.length,steps*width);
  if(width===161)assert.equal(calls[0].data[154],1);
});
