'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
const avg=P.avg;
const all=ar(4,i=>A.read('end_swap_'+i+'.jsonl')).flat(),limit=A.read('end_limit.jsonl');
assert.equal(all.length,128);assert.deepEqual(all.map(v=>v.id),limit.map(v=>v.id));
const result=[0,1].map(i=>{
 const rows=all.slice(i*64,i*64+64),pairs=limit.slice(i*64,i*64+64),flat=rows.flatMap(r=>[r.related,r.foreign]);
 const rng=P.rng(815137),draws=ar(10000,()=>ar(64,i=>8*Math.floor(rng()*8)+i%8));
 function contrast(d){
    const b=draws.map(ids=>avg(ids.map(i=>d[i]))).sort((a,b)=>a-b);
    return {gain:avg(d),interval:[b[250],b[9749]]};
 }
 const stages=ar(4,t=>{
   const arms=ar(4,j=>ar(7,k=>avg(flat.map(v=>v[t][j][k]))));
   const check=(a,b)=>contrast(rows.map(v=>avg([v.related,v.foreign].map(q=>q[t][a][0]-q[t][b][0]))));
   return {arms,overImmediate:check(2,1),overWire:check(0,1),mixtureOverWire:check(0,3)};
 });
 const counts=Object.fromEntries([1,2,4,8,12,24].map(t=>[t,Object.fromEntries(['outside','valid','diff'].map(k=>[k,pairs.reduce((s,q)=>s+q[t][k],0)]))]));
 const weighted=k=>pairs.reduce((s,q)=>s+q[4].valid*q.sym[k],0)/counts[4].valid;
 const symmetry={cases:64*96,counts,twins:pairs.reduce((s,q)=>s+q.sym.twins,0),risk:weighted('risk'),
    floor:weighted('floor'),gap:weighted('gap'),share:weighted('floor')/weighted('risk'),original:avg(pairs.map(q=>q.orig))};
 return {stages,symmetry};
});
console.log(JSON.stringify(result,null,1));
