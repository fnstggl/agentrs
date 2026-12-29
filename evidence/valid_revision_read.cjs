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
 const stats={start};
 for(const [family,set] of [['supported',[0,1]],['unrelated',[2]]]){
   const v=(name,t)=>rows.map(q=>avg(set.map(j=>t==null?q.out[j][name]:q.out[j][name][t])));
   const logs=rows.flatMap(q=>set.map(i=>q.out[i]));
   const out=stats[family]={count:logs.length,changed:logs.filter(v=>v.changed).length,tie:logs.filter(v=>v.tie).length,
     shape:ar(3,t=>avg(v('shape',t)))};
   for(const k of ['revise','locked','cross','replay','shapeOnly','ruleOnly','restart']){
     out[k]={loss:ar(3,t=>avg(v(k,t))),vs:ar(3,t=>diff(v(k,t),v('revise',t)))};
   }
   out.at32=avg(v('at32'));out.mean16=avg(v('mean16'));out.mean32=avg(v('mean32'));
   out.meanGain16=diff(v('revise',0),v('mean16'));out.meanGain32=diff(v('at32'),v('mean32'));
   out.reopen32=diff(v('revise',2),v('at32'));
   out.examples=diff(v('locked',2),v('revise',0));
   out.restartDiscrepancies=logs.filter(q=>Math.abs(q.restart[0]-q.revise[0])>1e-9).length;
 }
 return stats;
}
if(require.main===module){
 const a=ar(4,i=>A.read('valid_revision_'+i+'.jsonl')).flat();
 console.log(JSON.stringify([summarize(a.slice(0,64),29100),summarize(a.slice(64),30100)],null,1));
}
module.exports={summarize};
