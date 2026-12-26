const labels={'00000':'Fist','01000':'One','01100':'Peace','01110':'Three','01111':'Four','11111':'Open Hand','00001':'Pinky','10000':'Thumbs Up'};export const targets=Object.freeze(Object.values(labels));
export function nextTarget(previous='',random=Math.random){const choices=targets.filter(t=>t!==previous);return choices[Math.floor(random()*choices.length)];}export function classify(states){if(!Array.isArray(states)||states.length!==5||states.some(x=>x!==0&&x!==1))return null;return labels[states.join('')]||null}

// Inspect arbitrary recorded or synthetic five-bit states, not camera images.
export function inspectBatch(text){
 if(typeof text!=='string'||text.length>2000)throw new TypeError('Enter at most 100 five-bit patterns.');
 const patterns=text.trim().split(/[\s,]+/);
 if(!patterns.length||patterns.length>100||patterns.some(p=>!(/^[01]{5}$/).test(p)))
  throw new TypeError('Enter 1–100 five-bit patterns (0 or 1 for each finger).');
 return patterns.map(pattern=>{
  const states=[...pattern].map(Number);
  return {pattern,count:states.reduce((a,b)=>a+b,0),label:classify(states)};
 });
}
export function allPatterns(){
 return Array.from({length:32},(_,i)=>i.toString(2).padStart(5,'0')).join('\n');
}
