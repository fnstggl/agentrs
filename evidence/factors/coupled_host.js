'use strict';
// Resettable digital control. A three-position controller enables
// updates of an output latch. Only the latch is observable.
const H=require('./host'),{random,perm}=require('../latent_lab/host');
function device(id){
 const r=random(id*22573+99),p=perm(r),keys=perm(r);
 const ops=H.primitive(id),target=r(3);
 const table=[...p].map(c=>ops[c]);
 const init=r(2);
 function step(q,b,x){
  const k=keys.indexOf(String(x));
  const next=+table[x][q];
  let y=b;
  if(k===0)y=0;
  if(k===1)y=1;
  if(k>=2&&q===target)y=1-b;
  return [next,y];
 }
 function answer(w){
  let q=0,b=init,y='';
  for(let c of w){[q,b]=step(q,b,+c);y+=b}
  return y;
 }
 const probes=H.tape(3719*id+33,32,12),qs=H.tape(21787*id+13,128,24);
 return {init,step,answer,probes,qs};
}
module.exports={device};
