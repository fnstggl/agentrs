'use strict';
// Live integration of the prospective search. Preserve the frozen competitors.
const {Frontier}=require('./frontier'),C=require('./cover'),L=require('./latent');
const {lock,design}=require('./compete'),{run}=require('./grow');
function learn(initial,weights,ask,{slots=8,stateCap=6,visits=80000,storage=4096,keep=64,ban=[],allowStop=false}={}){
 const F=new Frontier(6,stateCap,storage),A=L.init(weights),used=new Set(ban);
 const log=[],plans={steps:0,discarded:0};
 if(!Number.isInteger(slots)||slots<0||slots>32||initial.length>32||
     used.size+initial.length+slots>=6**5)throw Error('budget');
 function record(w,y){
  if(typeof w!=='string'||w.length!==12||used.has(w))throw Error('word');
  F.add([[w,y]]);L.add(A,[[w,y]]);used.add(w);
 }
 for(let [w,y] of initial)record(w,y);
 const report=()=>({search:{...F.work},local:{...A.bill},planning:{...plans}});
 for(let left=slots;left>=0;left--){
  const old=L.build(A);
  const expanded=old.failed.length+old.edits.length>0;
  const status=expanded?F.advance(visits,keep):'local';
  const pop=F.programs(keep);
  const seen=new Set(A.cells.flatMap((c,i)=>c.length?[i]:[]));
  const action=require('./stopping').certificate(status,F.live,seen,allowStop&&lock(old,pop)?.type==="shared");
  if(!left||action==='stop'){

   if(seen.size!==42)throw Error('missing coverage');
   return {lock:lock(old,pop),status,action,bill:report(),log,exhausted:F.exhausted};
  }
  const reserve=C.permit(6,seen,left);
  if(action==='cover')reserve.forced=true;
  const plan=pop.length?design(pop,F.rows,used,reserve,plans):null;
  const fallback=plan?null:C.decision(A,left,used);
  const w=(plan||fallback).w;
  const predictions=pop.map(g=>run(g,w).bits);
  if(used.has(w))throw Error('duplicate');
  const event=JSON.stringify({w,status,bill:report(),plan,fallback,pop,predictions});
  const y=ask(w,event);
  record(w,y);
  log.push([JSON.parse(event),y]);
 }
}
module.exports={learn};
