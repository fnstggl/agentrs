'use strict';
const P=require('./prior.cjs'),A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function report(data,source){
 assert.deepEqual(data.map(q=>q.id),source.map(q=>q.id));
 return [0,1].map(panel=>{
   const start=64*panel,rows=data.slice(start,start+64);
   assert.deepEqual(rows.map(q=>q.id),ar(64,j=>27100+panel*1000+j));
   const rng=P.rng(194361),draws=ar(10000,()=>ar(64,i=>8*Math.floor(rng()*8)+i%8));
   function diff(a,b){
     const d=a.map((u,i)=>u-b[i]),v=draws.map(ix=>P.avg(ix.map(k=>d[k]))).sort((x,y)=>x-y);
     return {gain:P.avg(d),lo:v[250],hi:v[9749],wins:d.filter(x=>x>1e-12).length,losses:d.filter(x=>x< -1e-12).length};
   }
   const stats={};
   for(const [family,set] of [['supported',[0,1]],['unrelated',[2]]]){
     const get=(name,t)=>rows.map((q,i)=>P.avg(set.map(j=>name==='prior'?source[start+i].arms[j].joint[t]:q.arms[j].scores[name].grade[t])));
     stats[family]=[0,1].map(t=>{
       const ref=get('dir',t),out={designed:P.avg(ref)};
       for(const k of ['same','assigned','prior']){
         const a=get(k,t);out[k]={loss:P.avg(a),...diff(a,ref)};
       }
       return out;
     });
     stats[family+'Exact']=Object.fromEntries(['dir','same','assigned','prior'].map(k=>[k,P.avg(get(k,2))]));
   }
   stats.different=rows.flatMap(q=>q.arms).filter(a=>a.d.dir!==a.d.same).length;
   stats.pass=stats.supported.every(r=>r.same.lo>0&&r.assigned.lo>0)&&stats.unrelated.every(r=>r.assigned.lo>-.01);
   return stats;
 });
}
module.exports={report};
if(require.main===module){
 const x=ar(8,j=>A.read('bound_data_'+j+'.jsonl')).flat();
 console.log(JSON.stringify(report(process.argv.slice(2).flatMap(n=>A.read(n)),x),null,1));
}
