'use strict';
const R=require('./transit_read.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),J=require('./pursue_fit.cjs');
function analyze(H){
 const gap=R.compare(H.length,970123),price=J.price;
 function context(K){
   const collect=f=>H.map(h=>P.avg(K.map(k=>f(h[k]))));
   const recommendation={},raw={},delta={};
   for(const a of ['tree','small','shuffled','info','fixed',0,1,2,3,4]){
     const step=s=>typeof a==='number'?a:s.policies[a];
     const count=collect(step),risk=collect(s=>s.out.mix.loss[step(s)]),refit=collect(s=>s.out.mix.refits[step(s)]);
     const utility=risk.map((v,i)=>v+price*count[i]),good=collect(s=>+(s.out.mix.loss[step(s)]<=.01));
     raw[a]={count,risk,refit,utility};
     recommendation[a]={count:P.avg(count),risk:P.avg(risk),refit:P.avg(refit),cost:P.avg(utility),rate:P.avg(good)};
   }
   for(const [a,r] of Object.entries(raw))if(a!=='tree'){
     delta[a]={};for(const k of Object.keys(r))delta[a][k]=gap(r[k],raw.tree[k]);
   }
   const early={},curve={},diff={},late={};
   for(const k of ['mix','empty','flex','perm','forced']){
     early[k]=collect(s=>P.avg(s.out[k].loss.slice(0,3)));
     curve[k]=T.ar(5,i=>P.avg(collect(s=>s.out[k].loss[i])));
     diff[k]=gap(early[k],early.mix);
     late[k]=gap(collect(s=>s.out[k].refits[4]),collect(s=>s.out.mix.refits[4]));
   }
   const pass=['small','shuffled','info','fixed',0,1,2,3,4].every(k=>delta[k].utility.positive);
   return {recommendation,delta,pass,curve,diff,late,early:Object.fromEntries(Object.entries(early).map(([a,v])=>[a,P.avg(v)]))};
 }
 const linked=context(['linked']),independent=context(['independent']),overall=context(['linked','independent']);
 const classPass=['empty','flex','perm'].every(a=>linked.diff[a].positive);
 const stopPass=overall.pass&&overall.delta[4].risk.lo>-.005&&overall.delta[4].count.mean>=1;
 return {linked,independent,overall,classPass,stopPass,chosenGeneral:H.filter(h=>h.summary.prob>.5).map(h=>h.id),
  times:T.ar(3,i=>H.reduce((s,h)=>s+h.times[i],0))};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('pursue',300)),null,2));
