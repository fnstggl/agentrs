'use strict';
const Q=require('./group_learn.cjs'),W=require('./group_spectrum.cjs'),P=require('./prior.cjs'),
 {ar}=require('./temporal.cjs');
function randomSplit(history){
 let best=Infinity,rules;
 const r=P.rng(956318);
 for(let j=0;j<4;j++){
   const ids=ar(history.length);
   for(let i=ids.length-1;i>0;i--){
      const k=Math.floor((i+1)*r());[ids[k],ids[i]]=[ids[i],ids[k]];
   }
   const candidate=[0,1].map(k=>W.learn(ids.filter((_,i)=>i%2===k).map(i=>history[i])).best);
   const loss=P.avg(history.map(q=>Math.min(...candidate.map(g=>Q.evidence(g,q)))));
   if(loss<best){rules=candidate;best=loss}
 }
 return rules;
}
function learn(rows){
 const full=Q.grow(rows),early=Q.grow(rows.slice(0,64)),replay=Q.grow(ar(256,i=>rows[i%64]));
 return {full:full.rules,first:full.initial,one:[full.pooled,full.pooled],random:randomSplit(rows),
    early:early.rules,replay:replay.rules};
}
module.exports={learn};
