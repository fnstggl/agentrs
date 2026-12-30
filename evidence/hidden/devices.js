'use strict';
const H=require('../factors/host'),{random,perm,stream}=require('../latent_lab/host');
const {identify}=require('../factors/teach');
function tape(seed,n,len){
 const r=random(seed),w=new Set();
 while(w.size<n)w.add(stream(r,len));
 return [...w];
}
function history(id){
 const result=identify(H.practice(id,1),H.donor(id,1));
 const diversity=k=>new Set(k.split('/')).size;
 const bank=result.learned.map(([k])=>k).sort((a,b)=>diversity(b)-diversity(a)||(a<b?-1:1)).slice(0,1);
 return {result,bank};
}
function fixture(id,kind){
 const level={binary:2,ternary:3,keep:1,relabel:1}[kind];
 if(!level)throw Error('kind');
 const r=random(41381*id+172),ops=H.primitive(id),p=perm(r);
 const controls=[...p].map(x=>ops[x]);
 const rules=Array.from({length:18},()=>{
  const event=r(level),sense=r(2),enabled=r(4)!==0;
  const change=r(4),at=r(level);
  return {event,sense,enabled,change,at};
 });
 function step(q,z,x){
  const a=rules[6*q+x];
  const y=a.sense^Number(a.enabled&&a.event===z)^Number(kind==='relabel');
  const v=[z,(z+1)%level,(z+level-1)%level,a.at][a.change];
  return [+controls[x][q],v,y];
 }
 function answer(w){
  let q=0,z=0,b,y='';
  for(let c of w){[q,z,b]=step(q,z,+c);y+=b}
  return y;
 }
 const words=tape(58741*id+111,32,12),questions=tape(19289*id+37,128,24);
 return {step,answer,words,questions};
}
module.exports={history,fixture};
