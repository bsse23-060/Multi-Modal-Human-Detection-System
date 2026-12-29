import test from 'node:test';
import assert from 'node:assert/strict';
import {classify,targets,nextTarget,inspectBatch,allPatterns} from '../docs/engine.mjs';
test('all eight recognized gestures appear as targets including Pinky',()=>{
  const recognized=Array.from({length:32},(_,i)=>classify([...i.toString(2).padStart(5,'0')].map(Number))).filter(Boolean);
  assert.deepEqual(new Set(targets),new Set(recognized));
  assert.ok(targets.includes('Pinky'));
});
test('the next round cannot repeat previous target and every other target is reachable',()=>{
  for(const prev of targets){
    const choices=Array.from({length:targets.length-1},(_,i)=>nextTarget(prev,()=>(i+.5)/(targets.length-1)));
    assert.equal(new Set(choices).size,targets.length-1);
    assert.ok(!choices.includes(prev));
  }
});
test('all 32 patterns cover exactly eight recognized labels and no classification of unknown input',()=>{
 const rows=inspectBatch(allPatterns());assert.equal(rows.length,32);
 assert.equal(rows.filter(r=>r.label!==null).length,8);
 assert.deepEqual(rows[0],{pattern:'00000',count:0,label:'Fist'});
 assert.deepEqual(rows[31],{pattern:'11111',count:5,label:'Open Hand'});
 assert.equal(inspectBatch('00101')[0].label,null);
 for(const x of ['','1002','011002','011xx',Array(101).fill('00000').join(' ')])assert.throws(()=>inspectBatch(x),TypeError);
});

import {inspectFrame,exampleFrame} from '../docs/engine.mjs';
test('normalized frame: example, mirrored left hand, tied joints and malformed coordinates',()=>{
  const points=JSON.parse(exampleFrame);
  assert.deepEqual(inspectFrame(exampleFrame,'Right'),{pattern:'01100',count:2,label:'Peace'});
  assert.equal(inspectFrame(JSON.stringify(points.map(p=>({x:1-p.x,y:p.y}))),'Left').label,'Peace');
  for (const hand of ['Left','Right']) {
    assert.equal(inspectFrame(JSON.stringify(Array(21).fill({x:.5,y:.5})),hand).label,'Fist');
  }
  for (const bad of [null, {x:'0.5',y:0}, {x:0,y:1.01}, {x:-.01,y:0}, {x:0}]) {
    const broken=points.slice(); broken[20]=bad;
    assert.throws(()=>inspectFrame(JSON.stringify(broken),'Right'),/Point 20/);
  }
  for(const bad of ['null','{','[]',JSON.stringify(points.slice(1)),JSON.stringify([...points,points[0]]),' '.repeat(16001)]) {
    assert.throws(()=>inspectFrame(bad,'Left'),TypeError);
  }
  assert.throws(()=>inspectFrame(exampleFrame,'unknown'),/Left or Right/);
});
