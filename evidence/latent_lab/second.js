'use strict';
const B=require('./compete'),H=require('./host'),L=require('./latent'),G=require('./grow'),V=require('./vm');
const fs=require('fs'),assert=require('node:assert/strict');
const hash=x=>require('crypto').createHash('sha256').update(JSON.stringify(x)).digest('hex');
const prior=require('./practice.json').model.weights;
function compare(g,h){
 let todo=[[0,0,'']],seen=new Set();
 for(let [s,t,p] of todo){
  if(seen.has(s+':'+t))continue;
  seen.add(s+':'+t);
  for(let x=0;x<6;x++){
   let i=6*s+x,j=6*t+x;
   if(g.emit[i]!==h.emit[j])return p+x;
   todo.push([g.dest[i],h.dest[j],p+x]);
  }
 }
 return null;
}
function test({seed,truth,initial},silent){
 const f=w=>G.run(truth,w).bits;
 const rng=H.random(113+seed);
 const late=Array.from({length:16},()=>H.stream(rng,12));
 const r=H.random(100+seed);
 const queries=Array.from({length:128},()=>H.stream(r,24));
 const data=initial.map(w=>[w,f(w)]);
 const log=[];
 function ask(w,raw){
  let e=JSON.parse(raw);
  assert.equal(e.w,w);
  assert.equal(e.predictions.length,e.pop.length);
  assert(!data.some(t=>t[0]===w));
  for(let [i,g] of e.pop.entries()){
   assert(G.matches(g,data));
   assert.equal(V.runner(G.program(g))(w),e.predictions[i]);
  }
  log.push({digest:hash(e),w,plan:e.plan,distinct:new Set(e.predictions).size,size:e.pop.length});
  const y=f(w);data.push([w,y]);return y;
 }
 const h=B.study(data.slice(),prior,ask,silent,late);
 assert.equal(data.length,16);
 data.push(...late.map(w=>[w,f(w)]));
 assert.equal(new Set(data.map(t=>t[0])).size,32);
 const {old,lock,g,bill,search,work}=h;
 const raw={live:lock?.raw||null,old:null};
 try{raw.old=V.compile(old)}catch(e){if(e.message!=='D01 cap')throw e}
 const cold={};
 for(let [k,rows] of Object.entries({ordered:data.slice(0,16),reverse:data.slice(0,16).reverse(),all:data})){
  const a=L.init(prior);L.add(a,rows);
  const result=G.solve(rows,B.options);
  const chosen=B.lock(L.build(a),result.found);
  cold[k]={work:result.bill,kind:chosen?.type||null};
  raw[k]=chosen?.raw||null;
 }
 if(g){
  // Before scoring remove only the highest memory bit by zeroing its store.
  const obj=JSON.parse(raw.live);
  const j=obj.initial.length-1;
  if(j>=0){
   const write=obj.nodes.find(([op,i])=>op==='write'&&i===j);
   const prev=write[2];write[2]=1;
   raw.cut=JSON.stringify(obj);
   write[2]=prev;
   assert.equal(JSON.stringify(obj),raw.live);
  }
 }
 let scores={};
 for(let n of [16,32]){
  scores[n]={};
  for(let [arm,graph] of Object.entries(raw)){
   if(n===16&&arm==='all')continue;
   if(!graph){scores[n][arm]=null;continue}
   const reader=V.refit(graph,data.slice(0,n));
   const counts=H.score(reader.predict,queries.map(w=>[w,f(w)]));
   scores[n][arm]={head:reader.head,...counts};
  }
 }
 return {seed,silent,bill,work,search,log,data,raw,cold,selected:lock?.type||null,
  disagreement:g?compare(g,truth):'no shared graph',scores};
}
for(let i=1;i<=6;i++){
 const x=JSON.parse(fs.readFileSync(__dirname+'/grow_a'+i+'.jsonl','utf8').split('\n')[0]);
 for(let s of [false,true])console.log(JSON.stringify(test(x,s)));
}
