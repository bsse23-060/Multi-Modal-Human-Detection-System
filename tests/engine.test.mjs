import test from 'node:test';
import assert from 'node:assert/strict';
import {classify,targets,nextTarget} from '../docs/engine.mjs';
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