'use strict';
const P=require('./prior.cjs'),A=require('./internal_panel.cjs'),S=require('./sqlite_policy.cjs'),{ar}=require('./temporal.cjs');
function read(rows,shift){
 const panel=rows.filter(v=>v.shift===shift);
 if(panel.length!==128||panel.some((v,i)=>v.profile!==Math.floor(i/4))||new Set(panel.map(q=>q.seed)).size!==128)throw Error('panel');
 const r=P.rng(84005),ix=Uint8Array.from({length:1280000},(_,i)=>4*Math.floor(i/4%32)+Math.floor(4*r()));
 const sum=x=>x.reduce((s,t)=>s+t,0);
 function compare(x){
    const z=new Float64Array(10000);
    for(let t=0,j=0;t<z.length;t++){
       let s=0;for(let i=0;i<128;i++)s+=x[ix[j++]];z[t]=s/128;
    }
    z.sort();return {gain:P.avg(x),lo:z[250],hi:z[9749],wins:x.filter(t=>t>1e-10).length,losses:x.filter(t=>t< -1e-10).length};
 }
 const cost=(q,name,n)=>q[name].regret[n]+q[name].spent[n]/q.oracle;
 const means={},over={};
 for(const name of S.names){
   const z=means[name]={};
   for(const n of [0,1,2,4,8]){
     z[n]={excess:P.avg(panel.map(q=>q[name].regret[n])),spent:P.avg(panel.map(q=>q[name].spent[n])),
       includingProbes:P.avg(panel.map(q=>cost(q,name,n)))};
   }
   z.ms=sum(panel.map(q=>q[name].ms));
   if(name==='relation')continue;
   over[name]=compare(panel.map(q=>q[name].regret[4]-q.relation.regret[4]));
 }
 const saved=compare(panel.map(q=>q.relation.regret[0]-cost(q,'relation',4)));
 return {shift,means,over,saved,oracle:P.avg(panel.map(q=>q.oracle)),basic:over.random.lo>0,
   learned:['short','pooled','guess','wire','impact','variance'].every(k=>over[k].lo>0)};
}
if(require.main===module){
 const rows=A.read('sqlite_data.jsonl');
 console.log(JSON.stringify([read(rows,false),read(rows,true)],null,1));
}
module.exports={read};
