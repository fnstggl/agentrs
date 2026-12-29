'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),avg=P.avg,{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
const rows=A.read('group_pair.jsonl');assert.equal(rows.length,96);
const result=ar(2,j=>{
  const data=rows.slice(48*j,48*j+48);
  assert.deepEqual(data.map(v=>v.id),ar(48,i=>25100+j*1000+i));
  const rng=P.rng(204691),ix=ar(10000,()=>ar(48,i=>8*Math.floor(6*rng())+i%8));
  const vals=(k,t)=>data.map(q=>avg(q[k].arr.slice(0,2).map(a=>a[t])));
  const diff=(k,t)=>{
    const a=vals(k,t),b=vals('different',t),d=a.map((v,i)=>v-b[i]);
    const samples=ix.map(ii=>avg(ii.map(i=>d[i]))).sort((v,w)=>v-w);
    return {gain:avg(d),ci:[samples[250],samples[9749]]};
  };
  const out={};
  for(const k of ['base','same','different']){
    out[k]={discriminates:data.filter(v=>v[k].conflict).length,mean:ar(4,i=>avg(vals(k,i))),
      unrelated:ar(2,i=>avg(data.map(q=>q[k].arr[2][i]))),vsDifferent:ar(2,i=>diff(k,i))};
  }
  return out;
});
console.log(JSON.stringify(result,null,1));
