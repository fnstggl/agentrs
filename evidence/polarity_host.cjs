'use strict';
// Host. Only [switch settings, measured response] pairs enter practice.
// Device gains are symmetric and independent. Separate input pools by a
// random permutation of 12-bit control settings, shared across all arms.
const P=require('./prior.cjs'),T=require('./temporal.cjs'),{ar}=T;
function shuffle(a,r){
 for(let i=a.length-1;i;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
 return a;
}
function code(r,type){
 const masks=shuffle(ar(4095,i=>i+1),r).slice(0,7);
 const signs=masks.map(()=>r()<.5?-1:1);
 function at(x){
   const q=masks.map((m,i)=>{
     let s=signs[i];for(let j=0;j<12;j++)if(m&x&(1<<j))s=-s;
     return s;
   });
   if(type===0)return Math.sign(q[0]+q[1]+q[2]);
   if(type===1)return q[0]===1?q[1]:q[2];
   if(type===2)return Math.sign(q.slice(0,5).reduce((a,b)=>a+b));
   return Math.sign(Math.sign(q[0]+q[1]+q[2])+Math.sign(q[3]+q[4]+q[5])+q[6]);
 }
 return at;
}
function stream(id){
 const r=P.rng(871001+id*1111),type=id%4;
 const all=shuffle(ar(4096),r),train=all.slice(0,3072),test=all.slice(3072);
 const hidden=code(r,type),other=code(r,type);
 const noise=()=>.48*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
 const sign=()=>r()<.5?-1:1;
 const practice=ar(256,()=>{
   const a=sign()*(.6+.8*r());
   return ar(6,()=>{const x=train[Math.floor(train.length*r())];return [x,a*hidden(x)+noise()]});
 });
 const mixed=practice.map(rows=>{
   const g=code(r,type),a=sign()*(.6+.8*r());
   return rows.map(([x])=>[x,a*g(x)+noise()]);
 });
 return {practice,mixed,hidden,other,test,type};
}
module.exports={stream};
