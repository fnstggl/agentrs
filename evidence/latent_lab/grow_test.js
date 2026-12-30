'use strict';
const assert=require('node:assert/strict');
const G=require('./grow'), V=require('./vm'),H=require('./host'),L=require('./latent');
const weights=require('./practice.json').model.weights;
function checkMachine(r,g){
 const raw=G.program(g);
 const exec=V.runner(raw);
 for(let i=0;i<48;i++){
  const w=H.stream(r,25);
  assert.equal(exec(w),G.run(g,w).bits);
 }
}
function difference(g,h){
 const todo=[[0,0,'']],seen=new Set();
 for(const [a,b,w] of todo){
  if(seen.has(a+':'+b))continue;
  seen.add(a+':'+b);
  for(let i=0;i<6;i++){
   const p=6*a+i,q=6*b+i;
   if(g.emit[p]!==h.emit[q])return w+i;
   todo.push([g.dest[p],h.dest[q],w+i]);
  }
 }
 return null;
}
function test(seed,g,initial,silent){
 const f=w=>G.run(g,w).bits, rows=initial.map(w=>[w,f(w)]);
 const ask=(w,receipt)=>{
  const event=JSON.parse(receipt);
  assert.equal(event.w,w);
  assert(!rows.some(([p])=>p===w));
  assert.equal(event.predictions.length,event.population.length);
  if(event.probed)assert(new Set(event.predictions).size>1);
  for(let [i,m] of event.population.entries()){
   assert(G.matches(m,rows));
   assert.equal(V.runner(G.program(m))(w),event.predictions[i]);
  }
  const y=f(w);rows.push([w,y]);return y;
 };
 const old=L.init(weights);L.add(old,rows);
 const initialFailed=L.build(old).failed;
 const result=G.learn(rows.slice(),weights,ask,8,{silent});
 let c=result.witness;
 if(c){
  for(let [output,prefix] of c.witnesses){
   assert.equal(output,c.tests.map(t=>f(prefix+t).at(-1)).join(''));
   assert(c.tests.every(t=>t.endsWith(c.key)&&rows.some(([w])=>w.startsWith(prefix+t))));
  }
 }
 const on=V.refit(result.graph||V.compile(result.old),rows);
 const r=H.random(100+seed),queries=Array.from({length:128},()=>H.stream(r,24));
 const score=p=>queries.filter(w=>p(w)===f(w)).length;
 const restart=G.solve(rows.slice().reverse());
 let cold=restart.found[0];
 let chosen=result.population?.[0];
 return {seed,silent,truth:g,initial,initialFailed,result,
  measured:{active:score(on.predict),old:score(V.refit(V.compile(result.old),rows).predict),
  restart:cold?score(V.refit(G.program(cold),rows).predict):null,firstDiff:chosen?difference(chosen,g):'no selection',
  coldDiff:cold?difference(cold,g):'no selection',restartWork:restart.bill}};
}
function three(){
 const dest=[],emit=[];
 for(let i=0;i<3;i++){
  dest.push((i+1)%3,i,i,0,(i+2)%3,2-i);
  emit.push(0,0,+(i===0),0,0,0);
 }
 return {size:3,dest,emit};
}
const r=H.random(249);
for(let n=1;n<=32;n++)checkMachine(r,{size:n,dest:Array.from({length:6*n},()=>r(n)),emit:Array.from({length:6*n},()=>r(2))});
const crafted=['12','012','0012','00012','3102','4101','5204','2505'].map(p=>p+H.stream(r,12-p.length));
assert(G.certificate(crafted.map(w=>[w,G.run(three(),w).bits])));
const tests=[[three(),crafted]];
for(let n of [3,4,5,6,7]){
 let g={size:n,dest:Array.from({length:6*n},()=>r(n)),emit:Array.from({length:6*n},()=>r(2))};
 tests.push([g,Array.from({length:8},()=>H.stream(r,12))]);
}
for(let [s,[g,w]] of tests.entries())for(let silent of [false,true]){
 const row=test(s,g,w,silent);
 console.log(JSON.stringify(row));
}
