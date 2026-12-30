'use strict';
const assert=require('node:assert/strict'),C=require('./cover'),L=require('./latent'),V=require('./vm');
const H=require('./host');
const prior=require('./practice.json').model.weights;
let partitions=0,debtTests=0;
for(let n=2;n<=9;n++){
 const W=C.walks(n),cells=W.map(w=>C.addresses(w,n));
 assert.deepEqual(cells.flat().sort((a,b)=>a-b),Array.from({length:n*(n+1)},(_,i)=>i));partitions++;
 for(let mask=0;mask<2**n;mask++){
  const seen=new Set(cells.flatMap((row,i)=>mask&(1<<i)?row:row.slice(0,-1)));
  let due=C.reserve(n,seen);
  assert.equal(due.length,n-mask.toString(2).replaceAll('0','').length);
  if(!due.length)continue;
  assert.equal(C.permit(n,seen,due.length+1).forced,false);
  assert.equal(C.permit(n,seen,due.length).forced,true);
  assert.throws(()=>C.permit(n,seen,due.length-1));
  for(const c of due){
   const withOne=new Set([...seen,...C.addresses(c.w,n)]);
   assert.equal(C.reserve(n,withOne).length,due.length-1);
  }
  debtTests++;
 }
}
let checked=0,commits=0,rivals=0,results=[];
function deploy(seed,mode,slots){
 const r=H.random(seed),table=Array.from({length:42},()=>r(2));
 // Independently indexed arbitrary Boolean table with six reset outputs.
 function f(w){let p=6,y='';for(let x of w){y+=table[6*p+Number(x)];p=Number(x)}return y}
 const init=Array.from({length:8},(_,i)=>'01234501234'+i.toString(6).padStart(2,'0')).map(w=>w.slice(1)).map(w=>[w,f(w)]);
 const banned=new Set(C.walks(6).flatMap(p=>['01234','00000','00123'].map(t=>p+t)));
 const history=[...init];
 const receipt=C.run(init,prior,(w,s)=>{
  const e=JSON.parse(s);
  assert.equal(w,e.w);assert.equal(w.length,12);
  assert(!banned.has(w)&&!history.some(t=>t[0]===w));
  const prev=V.runner(V.compile(e.model));
  assert.equal(e.before,prev(w));
  for(const {v,t,k,pred} of e.alternatives){
   const alt=V.runner(V.compile({...e.model,edits:e.model.edits.concat([[k,v]])}));
   assert.equal(alt(w),pred);assert.notEqual(e.before[t],pred[t]);
   for(let [p,y] of history)assert.equal(alt(p),y);
   rivals++;
  }
  commits++;
  const y=f(w);history.push([w,y]);return y;
 },slots,banned,12,mode);
 assert.deepEqual(receipt.lock.bases,table);
 assert.deepEqual(receipt.lock.edits,[]);
 const graph=V.runner(V.compile(receipt.lock));
 for(let i=0;i<128;i++){
  let w=H.stream(r,32);
  assert.equal(graph(w),f(w));checked++;
 }
 return {seed,mode,forced:receipt.log.filter(([e])=>e.forced).length,words:receipt.log.map(([e])=>e.w)};
}
for(const seed of [12,45,33,98]){
 const a=deploy(seed,'active',8),b=deploy(seed,'silent',8);
 results.push(a,b);
 assert.notDeepEqual(a.words,b.words);
}
assert.deepEqual(deploy(12,'active',8),results[0]);
let calls=0;
assert.throws(()=>C.run([],prior,()=>{calls++},5),/unfunded/);
assert.equal(calls,0);
assert.throws(()=>C.run([],prior,()=>'bad',6),/measurement/);
console.log(JSON.stringify({partitions,debtTests,commits,rivals,checked,results}));
