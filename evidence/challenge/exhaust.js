'use strict';
const {Counter,walk,fromModel}=require('./counter'),assert=require('node:assert/strict');
const {machine,compile}=require('../hidden/solver'),{run}=require('../latent_lab/grow');
const bits=(v,n)=>Array.from({length:n},(_,i)=>(v>>i)&1);
// Independently list every fully specified binary routing table, and
// require both histories supported. Four is a complete distinguishing
// horizon since there are at most four reachable state pairs.
const ws=Array.from({length:30},(_,i)=>(i+2).toString(2).slice(1));
function trace(emit,d,w){
 let s=0,y='',mask=0;
 for(let x of w){
  const j=2*(+x)+s;
  mask|=1<<j;y+=emit[j];s=d[j];
 }
 return {y,mask};
}
let cases=0,splits=0,allKnown=0,applied=0,example=null;
for(let a=0;a<16;a++){
 const emit=bits(a,4),m={k:2,alphabet:2,table:[0,0],emit};
 const tables=Array.from({length:16},(_,i)=>bits(i,4));
 const pred=tables.map(d=>ws.map(w=>trace(emit,d,w)));
 for(let i=0;i<64;i++){
  const tape=bits(i,6).join(''),paid=tables.map(d=>trace(emit,d,tape));
  for(let j=0;j<16;j++){
   cases++;
   const solver=new Counter(m);
   solver.add([[tape,paid[j].y]]);
   const {best,status}=solver.challenge(tables[j],4,128);
   assert.equal(status,'complete');
   const oracle=ws.find((w,t)=>{
    const p=pred[j][t];
    if(p.mask&~paid[j].mask)return false;
    return paid.some(({y,mask},l)=>y===paid[j].y&&!(pred[l][t].mask&~mask)&&pred[l][t].y!==p.y);
   });
   assert.equal(best?.w,oracle);
   if(!best)continue;
   splits++;
   assert.equal(trace(emit,best.dest,tape).y,paid[j].y);
   assert.equal(trace(emit,best.dest,best.w).y,best.right);
   assert.equal(trace(emit,tables[j],best.w).y,best.left);
   assert.notEqual(best.left,best.right);
   if(paid[j].mask===15&&trace(emit,best.dest,tape).mask===15){
    allKnown++;
    example??={m,tape,y:paid[j].y,incumbent:tables[j],best};
   }
   // Adversarial answer. The former incumbent must actually disappear.
   solver.add([[best.w,best.right]]);
   assert.throws(()=>solver.challenge(tables[j],4,128),/refuted/);
   assert.equal(solver.extend(128),'complete');
   assert(solver.live.length&&solver.live.every(d=>walk(m,d,best.w)===best.right));
   applied++;
  }
 }
}
assert(example);
const {m,tape,y,incumbent,best}=example;
const q=new Counter(m,1);q.add([[tape,y]]);
assert.equal(q.challenge(incumbent,4,0).status,'paused');
assert.equal(q.challenge(incumbent,4,100).status,'memory');
function model(dest){
 const edge=m.emit.map((e,i)=>2*dest[i]+e).concat(Array(8).fill(0));
 const a={mod:{d:1,table:Array(6).fill(0)},k:2,edge};
 const link=fromModel(a);
 for(let w of [tape,best.w])assert.equal(walk(link.m,link.dest,w),run(machine(a),w).bits);
 return compile(a);
}
console.log(JSON.stringify({cases,splits,allKnown,applied,example,graphs:[model(incumbent),model(best.dest)]}));
