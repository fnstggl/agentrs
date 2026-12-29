'use strict';
const R=require('./transit_read.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs');
function analyze(H){
 const gap=R.compare(H.length,83751);
 function panel(keys){
   const report={},d={};
   for(const a of ['original','segments','leaves','full','fixed']){
     const each=f=>H.map(h=>P.avg(keys.map(k=>f(h.record[k][a]))));
     const curve=T.ar(5,i=>each(r=>r.loss[i])),cold=each(r=>r.cold);
     d[a]={prefix:curve[0],one:curve[1],average:each(r=>P.avg(r.loss.slice(1))),eight:curve[4],cold};
     report[a]={loss:curve.map(P.avg),average:P.avg(d[a].average),cold:P.avg(cold)};
   }
   const contrast={};
   for(const [a,b] of [['full','original'],['full','leaves'],['full','segments'],['segments','original'],['leaves','original'],['fixed','original']]){
     contrast[a+'_'+b]=Object.fromEntries(Object.keys(d[a]).map(j=>[j,gap(d[b][j],d[a][j])]));
   }
   return {report,contrast};
 }
 const familiar=panel(['familiar']),changed=panel(['changed']),shared=panel(['familiar','changed']),
    misleading=panel(['misleading']),stable=panel(['stable']),overall=panel(['familiar','changed','misleading','stable']);
 const better=a=>['eight','cold'].every(j=>shared.contrast[a][j].positive);
 const safe=[stable,misleading].every(k=>['average','eight','cold'].every(j=>k.contrast.full_original[j].lo>-.005));
 const both=better('full_original')&&better('fixed_original')&&['eight','cold'].every(j=>
    [familiar,changed].every(k=>k.contrast.full_original[j].mean>0))&&safe;
 return {familiar,changed,shared,misleading,stable,overall,both,safe,
   geometry:better('segments_original')&&better('full_leaves'),
   transfer:better('leaves_original')&&better('full_segments'),times:T.ar(2,i=>H.reduce((s,h)=>s+h.times[i],0))};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('hinge',2100)),null,2));
