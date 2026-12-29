'use strict';
const T=require('./temporal.cjs'),R=require('./transit_read.cjs'),P=require('./prior.cjs');
function analyze(H){
 const gap=R.compare(96,83751);
 function one(keys){
   const d={},report={},contrast={};
   for(const a of Object.keys(H[0].record.familiar.arms)){
     const collect=f=>H.map(h=>P.avg(keys.map(k=>f(h.record[k].arms[a]))));
     const loss=T.ar(9,i=>collect(v=>v.loss[i])),early=collect(v=>(v.loss[1]+v.loss[2])/2);
     const curve=collect(v=>P.avg(v.loss.slice(1))),cold=collect(v=>v.cold);
     d[a]={early,curve,last:loss[8],cold};
     report[a]={loss:loss.map(P.avg),early:P.avg(early),curve:P.avg(curve),cold:P.avg(cold),
       reached:loss.map(v=>P.avg(v.map(x=>+(x<=.01))))};
   }
   const compare=(a,b)=>Object.fromEntries(Object.keys(d[a]).map(j=>[j,gap(d[a][j],d[b][j])]));
   for(const a of Object.keys(d))if(a!=='learn')contrast[a]=compare(a,'learn');
   contrast.fixed=compare('old','same');
   return {report,contrast};
 }
 const familiar=one(['familiar']),changed=one(['changed']),shared=one(['familiar','changed']),
    misleading=one(['misleading']),stable=one(['stable']),overall=one(['familiar','changed','misleading','stable']);
 const s=shared.contrast;
 const transfer=['old','foreign','clip','fixed'].every(a=>s[a].curve.positive)&&
     [familiar,changed].every(k=>k.contrast.old.curve.mean>0)&&s.old.last.positive&&s.old.cold.positive;
 const early=s.old.early.positive&&s.early.early.positive;
 const learnedFunction=s.syntax.curve.positive&&s.clipSyntax.curve.positive;
 const safe=[stable,misleading].every(k=>['curve','last','cold'].every(a=>k.contrast.old[a].lo>-.005));
 return {familiar,changed,shared,misleading,stable,overall,transfer,early,learnedFunction,safe,
   times:T.ar(2,i=>H.reduce((s,h)=>s+h.times[i],0))};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('motif',1100)),null,2));
