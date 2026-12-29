'use strict';
const A=require('./internal_panel.cjs'),R=require('./self_rule.cjs'),{ar}=require('./temporal.cjs'),
 fit=require('./learn_fit.cjs').fit,assert=require('node:assert/strict');
const read=(name,n,first)=>ar(n,i=>{
 const rows=A.read(name+'_'+i+'.jsonl');
 assert.deepEqual(rows.map(v=>v.id),ar(4,j=>first+4*i+j));
 for(const h of rows)assert.ok(h.rows.length===16&&h.rows.every(r=>r.samples.length===12&&r.samples.every(x=>x.length===20&&x.every(Number.isFinite))));
 return rows;
});
const source=read('learn_practice',24,12100).flat(),packs=read('self_practice',12,15100),sd=R.scales(source);
const data=source.map(h=>R.inputs(h,sd));
const lineages=[552021,552022,552023].map(seed=>R.train(data,seed));
const theta=lineages[0].founder,f=a=>R.derivative(a,data.slice(0,4),data.slice(4,8),true);
const errors=f(theta).grad.map((v,i)=>{
 const delta=h=>f(theta.map((z,j)=>z+(j===i?h:0))).value;
 return Math.abs((delta(1e-5)-delta(-1e-5))/2e-5-v);
});
assert.ok(Math.max(...errors)<1e-6);
const pupils=packs.map(hist=>{
 const job={ids:hist.map(v=>v.id),ridge:fit(hist,19),mean:R.pupil(R.start,hist,sd)};
 for(const [i,line] of lineages.entries()){
   const [g1,g2,g3]=line.records;
   const editors={founder:line.founder,g1:g1.live,g2:g2.live,g3:g3.live,fixed:g3.fixed,simple:g3.simple,cut:g3.live};
   for(const [k,w] of Object.entries(editors))job[k+i]=R.pupil(w,hist,sd,k==='cut');
 }
 return job;
});
console.log(JSON.stringify({sd,lineages,errors,pupils}));
