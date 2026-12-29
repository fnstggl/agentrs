'use strict';
const R=require('./transit_read.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function analyze(H){
 const gap=R.compare(H.length,863432);
 function one(cond){
   const report={},d={},contrast={};
   for(const a of ['keep','restart','joint','shapes','flex']){
     const collect=f=>H.map(h=>P.avg(cond.map(k=>f(h[k].record[a].cases,h[k].record[a].tree,h[k]))));
     const loss=T.ar(9,i=>collect(c=>(c.deep.loss[i]+c.middle.loss[i])/2));
     const cold=collect(c=>(c.deep.cold+c.middle.cold)/2),stable=collect(c=>c.stable.loss[8]);
     const exact=collect((c,t,s)=>+eq(t,s.hidden)),repaired=collect((c,t,s)=>+(!eq(s.record.keep.tree,s.hidden)&&eq(t,s.hidden)));
     const spoiled=collect((c,t,s)=>+(eq(s.record.keep.tree,s.hidden)&&!eq(t,s.hidden)));
     d[a]={first:loss[0],last:loss[8],cold,stable,exact};
     report[a]={loss:loss.map(P.avg),cold:P.avg(cold),stable:P.avg(stable),exact:P.avg(exact),repaired:P.avg(repaired),spoiled:P.avg(spoiled)};
   }
   for(const a of Object.keys(d))if(a!=='flex'){
     contrast[a]={};
     for(const j of ['first','last','cold','stable'])contrast[a][j]=gap(d[a][j],d.flex[j]);
     contrast[a].exact=gap(d.flex.exact,d[a].exact);
   }
   return {report,contrast};
 }
 const steady=one(['steady']),changed=one(['changed']),overall=one(['steady','changed']);
 const retention=steady.contrast.keep.last.lo>-.005&&steady.contrast.keep.cold.lo>-.005;
 const repair=steady.report.flex.repaired>steady.report.flex.spoiled&&steady.contrast.keep.last.positive;
 const shifted=['joint','keep','restart'].every(a=>['last','cold'].every(k=>changed.contrast[a][k].positive));
 const added=['last','cold'].every(k=>overall.contrast.shapes[k].positive)&&changed.contrast.shapes.last.lo>-.005;
 return {steady,changed,overall,retention,repair,shifted,added,promote:retention&&shifted&&added,
   times:T.ar(3,i=>H.reduce((s,h)=>s+h.times[i],0)),unique:H.reduce((s,h)=>s+h.steady.unique+h.changed.unique,0)};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('reconsider',700)),null,2));
