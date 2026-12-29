'use strict';
const R=require('./transit_read.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
function analyze(H){
 const gap=R.compare(H.length,536017);
 function pool(keys){
   const collect=f=>H.map(h=>P.avg(keys.map(k=>f(h.record[k],k))));
   const report={},d={},contrast={};
   for(const a of Object.keys(H[0].record.middle.result)){
     const loss=T.ar(9,i=>collect(r=>r.result[a].loss[i])),cold=collect(r=>r.result[a].cold);
     const match=collect((r,k)=>+(r.result[a].depth===['outer','middle','deep'].indexOf(k)));
     const curve=collect(r=>P.avg(r.result[a].loss.slice(1)));
     const reached=collect(r=>+(r.result[a].loss[8]<=.01));
     report[a]={loss:loss.map(P.avg),cold:P.avg(cold),curve:P.avg(curve),match:P.avg(match),reached:P.avg(reached)};
     d[a]={last:loss[8],cold,curve,match};
   }
   for(const a of Object.keys(d))if(a!=='active'){
     contrast[a]={};
     for(const k of ['last','cold','curve'])contrast[a][k]=gap(d[a][k],d.active[k]);
     contrast[a].localization=gap(d.active.match,d[a].match);
   }
   const restart=collect(r=>r.ref);
   return {report,contrast,restart:P.avg(restart),versusRestart:gap(restart,d.active.cold)};
 }
 const inside=pool(['middle','deep']),stable=pool(['stable']),outer=pool(['outer']);
 const safe=stable.contrast.keep.last.lo>-.005&&stable.contrast.keep.cold.lo>-.005;
 const tracking=inside.contrast.cross.localization.positive&&inside.report.active.match>.5;
 const structural=tracking&&safe&&['outer','outerSame','keep','cross'].every(a=>['last','cold'].every(k=>inside.contrast[a][k].positive));
 const buyer=['grid','variance'].every(a=>['curve','last'].every(k=>inside.contrast[a][k].positive));
 return {inside,stable,outer,middle:pool(['middle']),deep:pool(['deep']),safe,tracking,structural,buyer,
   times:T.ar(2,i=>H.reduce((s,h)=>s+h.times[i],0))};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('internal',900)),null,2));
