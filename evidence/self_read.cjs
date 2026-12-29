'use strict';
const assert=require('node:assert/strict'),A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),
 P=require('./prior.cjs'),avg=P.avg;
const units=['related','foreign'],seeds=[0,1,2];
const shared=['mean','ridge','direct','wire','blind','variance','passive'];
const get=(r,k,s)=>r[shared.includes(k)?k:k+s];
const controls=['fixed','simple','founder','g1','g2','cut',...shared];
function analyze(rows,first){
 const random=P.rng(450819);
 const indices=ar(10000,()=>ar(12,()=>Math.floor(random()*12)));
 assert.deepEqual(rows.map(r=>r.id),ar(48,i=>first+i));
 for(const [i,r] of rows.entries()){
   assert.equal(r.block,i>>2);
   assert.deepEqual(r.ids,ar(4,j=>15100+4*r.block+j));
   for(const k of units){
     assert.equal(Object.keys(r[k]).length,28);
     for(const x of Object.values(r[k]))assert.ok(x.slice(0,5).every(Number.isFinite));
   }
 }
 const cost=rows.reduce((s,r)=>s+r.ms,0);
 const data=rows.flatMap(r=>units.flatMap(name=>seeds.map(s=>({b:r.block,s,name,r:r[name]}))));
 const result={first,cost,loss:{},effect:{},paths:{}};
 for(const k of ['g3',...controls]){
   result.loss[k]=ar(3,i=>avg(data.map(v=>get(v.r,k,v.s)[i])));
   if(k==='g3')continue;
   const D=data.map(({b,s,r,name})=>{
     const a=get(r,k,s),z=get(r,'g3',s);
     return {b,s,name,path:a[3]!==z[3],graph:a[4]!==z[4],d:ar(3,i=>a[i]-z[i])};
   });
   const changed=D.filter(x=>x.graph);
   result.paths[k]={trials:D.length,paths:D.filter(x=>x.path).length,graphs:changed.length,
     graphContribution:ar(3,j=>changed.reduce((s,q)=>s+q.d[j],0)/D.length),
     wins:D.filter(x=>x.d[1]>1e-10).length,hurt:D.filter(x=>x.d[1]<-1e-10).length};
   result.effect[k]=ar(3,i=>{
     const means=f=>avg(D.filter(f).map(x=>x.d[i]));
     const pack=ar(12,b=>means(x=>x.b===b)),perSeed=seeds.map(s=>means(x=>x.s===s));
     const boot=indices.map(ids=>avg(ids.map(k=>pack[k]))).sort((a,b)=>a-b);
     const gain=avg(pack),relative=gain/result.loss[k][i];
     return {gain,relative,interval:[boot[250],boot[9749]],perSeed,
       byRecipient:units.map(name=>means(x=>x.name===name)),pack,
       passed:boot[250]>0&&perSeed.every(v=>v>0)};
   });
 }
 result.recursive=['fixed','simple','founder','g2','cut'].every(k=>[1,2].every(j=>result.effect[k][j].passed))&&result.effect.fixed[1].relative>=.05;
 result.beatsSimple=shared.every(k=>[1,2].every(j=>result.effect[k][j].passed));
 return result;
}
function collect(){
 const rows=ar(6,i=>A.read('self_data_'+i+'.jsonl')).flat();
 assert.equal(rows.length,96);
 return [analyze(rows.slice(0,48),21100),analyze(rows.slice(48),22100)];
}
if(require.main===module)console.log(JSON.stringify(collect(),null,1));
module.exports={analyze,collect};
