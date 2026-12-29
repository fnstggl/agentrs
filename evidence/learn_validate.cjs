'use strict';
const A=require('./internal_panel.cjs'),J=require('./learn_fit.cjs'),P=require('./prior.cjs'),assert=require('node:assert/strict');
function run(){
 const h=J.train();assert.deepEqual(h,require('./learn_weights.json'));
 const forks=[],out={};
 for(let i=0;i<24;i++)for(const q of A.read('learn_practice_'+i+'.jsonl')){
   const rows=q.rows.map(r=>[r.choice,...r.samples.map(z=>+z.at(-1).toFixed(8))]);
   forks.push({id:q.id,rows});
 }
 const diagnosis=A.read('learn_diagnose.jsonl');
 for(let p=0;p<2;p++){
   const all=diagnosis.filter(v=>Math.floor(v.i/24)===p).flatMap(v=>v.records);
   assert.equal(all.length,96);
   for(const [i,r] of all.entries())assert.equal(r.id,16100+p*1000+i);
   out[p]={};
   for(const k of ['related','foreign'])out[p][k]=Object.fromEntries(Object.keys(all[0][k]).map(m=>[m,P.avg(all.map(q=>q[k][m]))]));
 }
 return {out,forks};
}
if(require.main===module)console.log(JSON.stringify(run()));
module.exports={run};
