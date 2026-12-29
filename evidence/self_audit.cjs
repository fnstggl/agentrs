'use strict';
const P=require('./prior.cjs'),R=require('./self_rule.cjs'),A=require('./internal_panel.cjs'),
 {ar}=require('./temporal.cjs'),W=require('./self_weights.json'),assert=require('node:assert/strict');
const avg=P.avg;
function surrogate(){
 const groups=ar(12,k=>A.read('self_practice_'+k+'.jsonl').map(h=>R.inputs(h,W.sd)));
 return W.lineages.map(({founder,records})=>{
    const evalOnPacks=editor=>avg(groups.map((train,i)=>R.derivative(editor,train,groups.filter((_,j)=>j!==i).flat(),true).value));
    return {founder:evalOnPacks(founder),generations:records.map(r=>[r.live,r.fixed,r.simple].map(evalOnPacks))};
 });
}
function summarize(rows){
 assert.equal(rows.length,48);
 const rng=P.rng(450819),ix=ar(10000,()=>ar(12,()=>Math.floor(rng()*12)));
 const K=['g3','fixed','g1','wire','wireFirst','wireLater'];
 const values=rows.flatMap(v=>['related','foreign'].flatMap(name=>ar(3,s=>{
   const q=v[name];
   return {id:v.id,b:v.block,name,s,...Object.fromEntries(K.map(k=>[k,k==='wire'?q.wire:q[k+s]]))};
 })));
 const means=Object.fromEntries(K.map(k=>[k,ar(7,i=>avg(values.map(r=>r[k][i])))]));
 function compare(a,b){
    return ar(4,j=>{
       const block=ar(12,k=>avg(values.filter(v=>v.b===k).map(v=>v[a][j]-v[b][j])));
       const boot=ix.map(ids=>avg(ids.map(i=>block[i]))).sort((x,y)=>x-y);
       return {gain:avg(block),interval:[boot[250],boot[9749]],withoutLargest:avg(block.slice().sort((x,y)=>Math.abs(x)-Math.abs(y)).slice(0,-1))};
    });
 }
 const worst=values.slice().sort((x,y)=>y.g3[2]-y.fixed[2]-x.g3[2]+x.fixed[2])[0];
 return {means,vsFixed:compare('fixed','g3'),vsFirst:compare('g1','g3'),first:compare('g3','wireFirst'),later:compare('g3','wireLater'),worst};
}
console.log(JSON.stringify({surrogate:surrogate(),panels:['a','b'].map(k=>summarize(A.read('self_'+k+'.jsonl')))},null,1));
