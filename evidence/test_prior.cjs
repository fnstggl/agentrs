"use strict";
const P=require('./prior.cjs'), A=require('./audit_prior.cjs');
const assert=require('node:assert/strict'),fs=require('node:fs');
const rows=Array.from({length:6},(_,i)=>fs.readFileSync(__dirname+'/prior_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
const totals=A.analyze(rows);
assert.deepEqual(totals,require('./prior_results.json'));
for(const [k,slots] of [['aligned',[0,1]],['opposite',[2]]]){
  let sum=0;
  for(const h of rows)for(const i of slots)for(let n=0;n<5;n++)sum+=h.rows[i].loss.live[n];
  assert(Math.abs(sum/(24*slots.length*5)-totals[k].scores.live.primary)<1e-12);
}
for(const mutate of [d=>d.pop(),d=>d[2]=d[3],d=>d[0].rows[0].trace.pop(),
  d=>d[5].rows[0].loss.live[2]=-1,d=>d[7].rows[0].loss.locked[0]+=1,
  d=>d[1].rows[0].trials.spread.loss[0]+=1]){
  const d=JSON.parse(JSON.stringify(rows));mutate(d);assert.throws(()=>A.verify(d));
}
// Regenerate one independent history through all exports and purchases.
const {wall,ms,...data}=rows[4],{wall:w,ms:m,...repeat}=P.panel(data.i);
function compare(x,y){
  if(typeof x==='number'){assert(Math.abs(x-y)<1e-11);return}
  if(x===null||typeof x!=='object'){assert.equal(x,y);return}
  assert.deepEqual(Object.keys(x),Object.keys(y));
  for(const k of Object.keys(x))compare(x[k],y[k]);
}
compare(repeat,data);
const {D,tests}=P.scenario(90111),h=tests[0], run=buy=>P.episode(D,P.uniform(D.H),h.start,buy,2491,'spread');
const a=run(h.open()),b=run(h.open()),alt=h.open(),c=run(x=>-1-alt(x));
assert.deepEqual(a,b);
assert.deepEqual(a.trace[0].x,c.trace[0].x);
assert.deepEqual(a.artifacts[0],c.artifacts[0]);
assert.notDeepEqual(a.artifacts[1],c.artifacts[1]);
const host=h.open();
for(const t of a.trace)assert.equal(host(t.x),t.reply);
assert.throws(()=>host(a.trace[0].x));
console.log('summary, six mutants, complete replay, prefix, intervention and budget passed');
