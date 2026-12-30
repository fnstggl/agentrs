'use strict';
const {Editor,blank,rng,run,score}=require('./editor');
const {teacher}=require('./fit');
const post=require('./fitted.json').w;
function tapes(seed){
 const r=rng(seed),g=teacher(r);
 return Array.from({length:32},()=>{
  const w=Array.from({length:12},()=>Math.floor(6*r())).join('');
  return [w,run(g,w)];
 });
}
function extract(){
 const pairs=[],records=[];
 for(let i=0;i<192;i++){
  const seed=11831+i*7919,rows=tapes(seed);
  for(let j=0;j<3;j++){
   const m=new Editor(blank(),j===0?0:1,seed+179*j);m.trace=true;
   m.add(rows.slice(0,8));const status=m.advance(3200,1);
   const begin=pairs.length;
   // At a first solution all earlier siblings on this DFS path were
   // fully exhausted. A timeout produces no preference example.
   for(let t=m.solved[0]?.trace;t;t=t.parent)
    for(let bad of t.refuted)pairs.push(t.f.map((x,k)=>x-bad[k]));
   records.push([status,m.work.nodes,m.work.steps,m.work.reject,pairs.length-begin]);
  }
 }
 return {pairs,records};
}
function learn(){
 const {pairs,records}=extract();
 const w=blank(),acc=w.map(()=>1),r=rng(17211);
 for(let epoch=0;epoch<10;epoch++){
  for(let t=pairs.length-1;t>0;t--){
   const i=Math.floor(r()*(t+1));
   [pairs[i],pairs[t]]=[pairs[t],pairs[i]];
  }
  for(let d of pairs){
   const err=1/(1+Math.exp(score(d,w)));
   for(let i=0;i<w.length;i++){
    const v=d[i]*err-.001*w[i];
    acc[i]+=v*v;w[i]+=.25*v/Math.sqrt(acc[i]);
   }
  }
 }
 return {w,n:pairs.length,splitExamples:pairs.filter(p=>p[0]!==0).length,records};
}
function solve(rows,w,limit,seed,noise=0){
 const m=new Editor(w,noise,seed);
 m.add(rows.slice(0,8));const status=m.advance(limit,1);
 const a=m.view()[0];
 let hits=0;
 if(a){
  for(let [w,y] of rows.slice(0,8))if(run(a.g,w)!==y)throw Error('inconsistent');
  for(let [w,y] of rows.slice(8)){
   const yhat=run(a.g,w);for(let j=0;j<12;j++)hits+=+(y[j]===yhat[j]);
  }
 }
 return [hits,m.work.nodes,m.work.steps,m.work.reject,a?.g.size||0,status];
}
function evaluate(w,n=128){
 const records=[];
 for(let i=0;i<n;i++){
  const seed=8200129+i*14813,rows=tapes(seed);
  const order=blank();order[0]=-1;order[1]=1;
  records.push([solve(rows,w,1800,seed),solve(rows,blank(),1800,seed),
   solve(rows,post,1800,seed),solve(rows,blank(),1800,seed,1),
   solve(rows,order,1800,seed),solve(rows,blank(),7200,seed)]);
 }
 const totals=records[0].map((_,j)=>{
  const a=records.map(r=>r[j]);
  return {solved:a.filter(r=>r[4]>0).length,hits:a.reduce((s,r)=>s+r[0],0),
   nodes:a.reduce((s,r)=>s+r[1],0),steps:a.reduce((s,r)=>s+r[2],0)};
 });
 return {totals,records};
}
module.exports={learn,evaluate,tapes};
if(require.main===module){
 const learned=learn();
 console.log(JSON.stringify(learned));
 console.log(JSON.stringify(evaluate(learned.w)));
}
