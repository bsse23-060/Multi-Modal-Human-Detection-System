import {classify,nextTarget,inspectBatch,allPatterns,inspectFrame,exampleFrame} from './engine.mjs';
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
function batch(){
 try{
  const rows=inspectBatch($('patterns').value);
  const recognized=rows.filter(row=>row.label!==null).length;
  $('batchSummary').textContent=recognized+' labeled of '+rows.length+' patterns; '+(rows.length-recognized)+' unlabelled. This is rule-table coverage, not camera accuracy.';
  $('results').replaceChildren(...rows.map((r,i)=>{const tr=document.createElement('tr');for(const v of [i+1,r.pattern,r.count,r.label??'Unlabelled']){const td=document.createElement('td');td.textContent=String(v);tr.append(td)}return tr}));
  $('batchError').textContent='';
 }catch(error){$('batchError').textContent=error.message;}
}
$('inspect').onclick=batch;
$('tableAll').onclick=()=>{$('patterns').value=allPatterns();batch()};
update();next();
function showFrame() {
  const result=$('frameResult');
  try {
    const {pattern,count,label}=inspectFrame($('frame').value,$('hand').value);
    result.textContent=pattern+' · '+count+(count===1?' finger':' fingers')+' · '+(label??'Unlabelled');
    $('frameError').textContent='';
  } catch (error) { result.textContent=''; $('frameError').textContent=error.message; }
}
function invalidateFrame(){ $('frameResult').textContent=''; $('frameError').textContent=''; }
$('frame').oninput=invalidateFrame;
$('hand').onchange=invalidateFrame;
$('readFrame').onclick=showFrame;
$('exampleFrame').onclick=()=>{ $('frame').value=exampleFrame; $('hand').value='Right'; showFrame(); };
