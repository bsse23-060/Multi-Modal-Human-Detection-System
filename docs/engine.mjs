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

// One precomputed, normalized 2D hand frame, in standard MediaPipe index order.
export function inspectFrame(text, hand) {
  if (hand !== 'Left' && hand !== 'Right') throw new TypeError('Choose Left or Right.');
  if (typeof text !== 'string' || text.length > 16000) throw new TypeError('Use at most 16,000 characters.');
  let points;
  try { points = JSON.parse(text); }
  catch { throw new TypeError('Enter a JSON array containing 21 landmark points.'); }
  if (!Array.isArray(points) || points.length !== 21)
    throw new TypeError('Expected exactly 21 landmark points for one hand.');
  for (const [i, point] of points.entries()) {
    if (!point || ![point.x, point.y].every(v => Number.isFinite(v) && v >= 0 && v <= 1))
      throw new TypeError('Point '+i+' needs numeric x and y between 0 and 1.');
  }
  const thumb = hand === 'Right' ? points[4].x < points[3].x : points[4].x > points[3].x;
  const states = [thumb, ...[8,12,16,20].map(tip => points[tip].y < points[tip-2].y)].map(Number);
  return {pattern:states.join(''), count:states.reduce((a,b)=>a+b,0), label:classify(states)};
}
export const exampleFrame = JSON.stringify(
  [[.49,.89],[.40,.77],[.34,.65],[.31,.57],[.36,.56],
   [.40,.62],[.38,.46],[.37,.32],[.36,.19], [.48,.59],[.49,.41],[.50,.29],[.52,.15],
   [.56,.62],[.59,.51],[.58,.60],[.55,.64], [.64,.70],[.68,.60],[.66,.68],[.62,.73]]
  .map(([x,y])=>({x,y})));
