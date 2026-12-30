'use strict';
const assert=require('node:assert/strict'),R=require('./rolling'),V=require('./vm'),G=require('./grow');
const weights=require('./practice.json').model.weights;
function fixture(w){
 let prev=0,bits='';
 for(let c of w){bits+=prev;prev=Number(c===String(4)||(+c<3&&prev===0))}
 return bits;
}
const starts=['001122334455','345012345012','134134134134','320123201232',
 '430321454021','553215410210','103300435102','412430531530'];
const data=starts.map(w=>[w,fixture(w)]);
const result=R.learn(data.slice(),weights,(w,record)=>{
 const e=JSON.parse(record);
 assert.equal(w,e.w);assert(!data.some(row=>row[0]===w));
 for(let [i,g] of e.pop.entries()){
  assert(G.matches(g,data));
  assert.equal(V.runner(G.program(g))(w),e.predictions[i]);
 }
 const y=fixture(w);data.push([w,y]);return y;
});
assert.equal(result.log.length,8);
assert(result.log.some(([e])=>e.plan));
assert.equal(result.lock.type,'shared');
const check=V.runner(result.lock.raw);
for(let [w,y] of data)assert.equal(check(w),y);
console.log(JSON.stringify({status:result.status,bill:result.bill,exhausted:result.exhausted,lock:result.lock,events:result.log.map(([e,y])=>[e.w,e.status,e.pop.length,y])}));
const early=R.learn(starts.map(w=>[w,fixture(w)]),weights,fixture,{allowStop:true});
assert.equal(early.action,'stop');assert.deepEqual(early.lock,result.lock);
assert(early.log.length<8);
const certificate=require('./stopping').certificate;
const full=new Set(Array.from({length:42},(_,i)=>i));
for(let state of ['sample','paused','memory','impossible'])assert.equal(certificate(state,[{edges:[0]}],full,true),'continue');
assert.equal(certificate('complete',[{edges:[-1]}],full,true),'continue');
assert.equal(certificate('complete',[{edges:[1]},{edges:[0]}],full,true),'continue');
console.log(JSON.stringify({mode:'conditional',bought:early.log.length,bill:early.bill,action:early.action,events:early.log.map(([e,y])=>[e.w,y])}));
