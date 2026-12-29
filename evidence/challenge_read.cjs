'use strict';
const R=require('./transit_read.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function analyze(H){
 const gap=R.compare(H.length,346901);
 function one(cond){
   const report={},d={},contrast={};
   for(const a of ['keep','plain','shapes','robust','random','active']){
     const collect=f=>H.map(h=>P.avg(cond.map(k=>f(h[k].record[a].cases,h[k].record[a].tree,h[k]))));
     const loss=T.ar(9,i=>i<2?null:collect(c=>(c.deep.loss[i]+c.middle.loss[i])/2));
     const cold=collect(c=>(c.deep.cold+c.middle.cold)/2),stable=collect(c=>c.stable.loss[8]);
     const exact=collect((c,t,s)=>+eq(t,s.hidden)),repaired=collect((c,t,s)=>+(!eq(s.record.keep.tree,s.hidden)&&eq(t,s.hidden)));
     const spoiled=collect((c,t,s)=>+(eq(s.record.keep.tree,s.hidden)&&!eq(t,s.hidden)));
     d[a]={two:loss[2],last:loss[8],cold,stable,exact};
     report[a]={buys:P.avg(collect((c,t,s)=>s.record[a].trace.length)),loss:loss.map(x=>x&&P.avg(x)),cold:P.avg(cold),stable:P.avg(stable),exact:P.avg(exact),repaired:P.avg(repaired),spoiled:P.avg(spoiled)};
   }
   for(const a of Object.keys(d))if(a!=='active'){
     contrast[a]={};
     for(const j of ['two','last','cold','stable'])contrast[a][j]=gap(d[a][j],d.active[j]);
     contrast[a].exact=gap(d.active.exact,d[a].exact);
   }
   return {report,contrast};
 }
 const steady=one(['steady']),changed=one(['changed']),overall=one(['steady','changed']);
 const guard=['steady','changed'].every(k=>{
   const c=(k==='steady'?steady:changed).contrast;
   return c.plain.last.lo>-.005&&c.plain.cold.lo>-.005&&c.plain.stable.lo>-.005;
 });
 const useful=['plain','shapes','robust','random'].every(k=>overall.contrast[k].last.positive&&overall.contrast[k].cold.positive);
 const novelty=overall.contrast.random.exact.positive;
 return {steady,changed,overall,guard,useful,novelty,pass:guard&&useful&&novelty,
 times:T.ar(2,i=>H.reduce((s,h)=>s+h.times[i],0))};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('challenge',1100)),null,2));
