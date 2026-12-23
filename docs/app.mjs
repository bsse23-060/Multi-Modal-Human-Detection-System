import {classify,nextTarget} from './engine.mjs';
const $=id=>document.getElementById(id);
const checks=[...document.querySelectorAll('[data-i]')];
let target='', score=0;
function state(){return checks.map(c=>Number(c.checked))}
function update(){const s=state();$('label').textContent=classify(s)||'Unlabelled combination';$('count').textContent=s.reduce((a,b)=>a+b,0)+' fingers';}
function clear(){checks.forEach(c=>c.checked=false);update();}
function next(){target=nextTarget(target);$('target').textContent=target;$('score').textContent='Score: '+score;}
checks.forEach(c=>c.onchange=update);
$('clear').onclick=clear;
$('submit').onclick=()=>{if(classify(state())===target){score++;$('feedback').textContent='Correct!';next();}else $('feedback').textContent='Not yet - try adjusting the fingers.';};
$('restart').onclick=()=>{score=0;clear();next();$('feedback').textContent='New game started';};
update();next();