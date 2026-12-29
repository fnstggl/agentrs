'use strict';
// Evaluation host. Only observations are sent to the induction routine.
// Keep device membership and signs outside it. Practice and questions
// never share switch addresses.
const J=require('./polarity_host.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function stream(id){
 const s=J.stream(id),other=J.stream(id+50000).hidden;
 const functions=[s.hidden,s.other,other];
 const rand=P.rng(648271+119*id);
 const observations=[],labels=[];
 // Balanced in 32-device packets, order randomized.
 for(let j=0;j<256;j+=32){
   const group=ar(32,i=>+(i>=16));
   for(let t=31;t>0;t--){
     const k=Math.floor(rand()*(t+1));[group[t],group[k]]=[group[k],group[t]];
   }
   labels.push(...group);
 }
 const sign=()=>rand()<.5?-1:1;
 const support=s.practice.map(rows=>rows.map(q=>q[0]));
 for(const [i,X] of support.entries()){
   const a=sign()*(.6+.8*rand()),f=functions[labels[i]];
   observations.push(X.map(x=>[x,a*f(x)+.48*Math.sqrt(-2*Math.log(1-rand()))*Math.cos(2*Math.PI*rand())]));
 }
 const earlier=observations.slice(0,64);
 return {s,observations,earlier,labels,functions};
}
module.exports={stream};
