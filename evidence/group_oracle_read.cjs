'use strict';
const A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),P=require('./prior.cjs'),avg=P.avg,assert=require('node:assert/strict');
const out=['a','b'].map((k,j)=>{
 const rows=A.read('group_oracle_'+k+'.jsonl');assert.deepEqual(rows.map(q=>q.id),ar(48,i=>25100+j*1000+i));
 const r=P.rng(204691),ix=ar(10000,()=>ar(48,i=>8*Math.floor(6*r())+i%8));
 return ar(3,t=>{
   const vals=rows.flatMap(q=>[q.old[t],q.alternative[t]]);
   const means=Object.fromEntries(['fitted','shape','rule','both','exact','correct'].map(x=>[x,avg(vals.map(q=>q[x]))]));
   means.common=ar(4,j=>avg(vals.map(q=>q.fixed[j])));
   for(const name of ['shape','rule','both']){
     const d=rows.map(q=>avg([q.old[t],q.alternative[t]].map(z=>z.fitted-z[name])));
     const boot=ix.map(a=>avg(a.map(i=>d[i]))).sort((a,b)=>a-b);
     means[name+'Gain']=[avg(d),boot[250],boot[9749]];
   }
   return means;
 });
});
console.log(JSON.stringify(out,null,1));
