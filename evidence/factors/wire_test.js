'use strict';
const V=require('../latent_lab/vm'),G=require('../latent_lab/grow'),W=require('./wire');
const {random,stream}=require('../latent_lab/host'),assert=require('node:assert/strict');
const r=random(3021);
let total=0;
for(let d of [2,3,4])for(let init of [0,1])for(let j=0;j<8;j++){
 const module={d,table:Array.from({length:6*d},()=>r(d))};
 const rules=Array.from({length:6},()=>{
  const mask=r(4);
  return {mask,col:Array.from({length:(mask&1?2:1)*(mask&2?d:1)},()=>r(2))};
 });
 const truth=W.machine({module,init,rules}),rows=Array.from({length:16},()=>{let w=stream(r,12);return [w,G.run(truth,w).bits]});
 const a=W.fit(module,init,rows,W.meter());
 assert(a);const p=W.machine(a);
 const actual=V.runner(W.compile(a)),sham=V.runner(W.compile(a,'sham'));
 for(let [w,y] of rows){assert.equal(actual(w),y);assert.equal(sham(w),y)}
 for(let i=0;i<24;i++){
  const w=stream(r,24);
  assert.equal(G.run(p,w).bits,actual(w));total++;
 }
}
console.log(total,'forecast/graph checks');
