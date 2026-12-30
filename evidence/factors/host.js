'use strict';
// Public synthetic systems. Never imported by the learner.
const {random,stream,perm}=require('../latent_lab/host');
function primitive(seed){
 const r=random(813411+59107*seed);
 const ops=[];
 while(ops.length<6){
  const op=Array.from({length:3},()=>r(3)).join('');
  if(!ops.includes(op))ops.push(op);
 }
 return ops;
}
function donor(id,n){
 const ops=primitive(id),r=random(6047*id+419*n),p=perm(r);
 const noise=Array.from({length:6},()=>[r(2),r(2)]);
 const emit=Array.from({length:6},()=>Array.from({length:6},()=>r(2)));
 return w=>{
  let s=0,z=0,y='';
  for(let c of w){
   y+=emit[s*2+z][+c];
   s=+ops[p[c]][s];z=noise[c][z];
  }
  return y;
 };
}
function tape(seed,n,len){
 const r=random(seed),seen=new Set();
 while(seen.size<n)seen.add(stream(r,len));
 return [...seen];
}
function practice(id,n){
 const f=donor(id,n);
 return tape(19903*id+338*n,96,12).map(w=>[w,f(w)]);
}
function recipient(id,kind){
 const r=random(15671*id+19),ops=primitive(id);
 const bindings=Array.from({length:3},()=>perm(r));
 const outcome=Array.from({length:27},()=>r(2));
 const arity=kind==='two'?2:kind==='three'?3:1;
 const table=bindings.slice(0,arity).map(p=>[...p].map(j=>ops[j]));
 const answer=w=>{
  let y='',s=Array(arity).fill(0);
  for(let c of w){
   s=s.map((v,i)=>+table[i][c][v]);
   const at=s.reduce((a,x)=>a*3+x,0);
   y+=outcome[at]^(+(kind==='relabel'));
  }
  return y;
 };
 return {answer,table,outcome,arity};
}
function scene(id,kind){
 const {answer}=recipient(id,kind);
 const words=tape(90001*id+3127,32,12);
 return {answer,words,initial:words.slice(0,8).map(w=>[w,answer(w)]),questions:tape(47917*id+701,128,24)};
}
module.exports={primitive,donor,practice,recipient,scene};
