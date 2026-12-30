'use strict';
const {investigate}=require('./intervene'),assert=require('node:assert/strict');
const {example,graphs}=require('./unit.json');
const {tape,y,m,incumbent,best}=example;
const edge=m.emit.map((v,i)=>2*incumbent[i]+v).concat(Array(8).fill(0));
const model={mod:{d:1,table:Array(6).fill(0)},k:2,edge};
const receipts=[];
for(let answer of [best.left,best.right,'00']){
 let calls=0;
 const result=investigate(model,[[tape,y]],{width:2,fuel:100,pay:(w,message)=>{
  calls++;const plan=JSON.parse(message);
  assert.equal(w,best.w);assert.deepEqual(plan.forecasts,[best.left,best.right]);
  return answer;
 }});
 assert.equal(calls,1);
 if(answer==='00')assert.equal(result.action,'reopen');
 else assert.equal(result.raw,graphs[+(answer===best.right)]);
 receipts.push(result);
}
const limited=investigate(model,[[tape,y]],{width:2,fuel:0,pay:()=>assert.fail()});
assert.equal(limited.action,'unresolved');
console.log(JSON.stringify(receipts));
