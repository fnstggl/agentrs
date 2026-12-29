'use strict';
const P=require('./prior.cjs'),A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
const avg=P.avg;
function summarize(rows,start){
 assert.deepEqual(rows.map(q=>q.id),ar(64,j=>start+j));
 const rng=P.rng(194361),draws=ar(10000,()=>ar(64,i=>8*Math.floor(rng()*8)+i%8));
 function diff(a,b){
   const d=a.map((u,i)=>u-b[i]),v=draws.map(ix=>avg(ix.map(k=>d[k]))).sort((x,y)=>x-y);
   assert.ok(d.every(Number.isFinite));
   return {gain:avg(d),lo:v[250],hi:v[9749],wins:d.filter(x=>x>1e-12).length,losses:d.filter(x=>x< -1e-12).length,withoutBest:(avg(d)*64-Math.max(...d))/63};
 }
 const stats={start,totalMs:rows.reduce((s,v)=>s+v.ms,0)};
 for(const [family,set] of [['supported',[0,1]],['unrelated',[2]]]){
   const v=(name,t)=>rows.map(q=>avg(set.map(j=>q.arms[j][name][t])));
   const logs=rows.flatMap(q=>set.map(i=>q.logs[i]));
   const out=stats[family]={count:logs.length,possible:logs.filter(v=>v.pair.possible).length,veto:logs.filter(v=>v.reject).length};
   for(const k of Object.keys(rows[0].arms[0])){
     const baseline=['chosen','assigned','same'].includes(k)?'chosen':'audit';
     out[k]={loss:[0,1].map(t=>avg(v(k,t))),vs:[0,1].map(t=>diff(v(k,t),v(baseline,t)))};
   }
   out.searchOverOld=[0,1].map(t=>diff(v('old',t),v('search',t)));
   out.auditOverThird=[0,1].map(t=>diff(v('chosen',t),v('audit',t)));
 }
 const passed=k=>stats.unrelated[k].vs[0].lo>0&&stats.unrelated[k].vs[1].lo>-.01&&stats.supported[k].vs.every(d=>d.lo>-.01);
 stats.confirmed=['same','assigned'].every(k=>stats.supported[k].vs.every(d=>d.lo>0));
 stats.reject=passed('noAudit')&&passed('rotated');
 stats.replace=stats.reject&&passed('search');
 return stats;
}
if(require.main===module){
 const a=ar(8,i=>A.read('valid_data_'+i+'.jsonl')).flat();
 console.log(JSON.stringify([summarize(a.slice(0,64),29100),summarize(a.slice(64),30100)],null,1));
}
module.exports={summarize};
