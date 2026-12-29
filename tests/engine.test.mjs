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
