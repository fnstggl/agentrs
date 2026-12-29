'use strict';
// Center every response and feature inside its own counterfactual set.
// The network-free fitted ranker stores three vectors, indexed only by
// how many observations have arrived. No episode is retained.
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function fit(histories,n,pooled=false){
 return ar(3,stage=>{
   const samples=[];
   for(const h of histories)for(const {t,arm,samples:choices} of h.rows){
     if(!pooled&&(t===0?0:t<3?1:2)!==stage)continue;
     const rows=choices.map(z=>[...z.slice(0,n),-Math.log(.004+z.at(-1))]);
     const mean=ar(n+1,j=>P.avg(rows.map(z=>z[j])));
     for(const z of rows)samples.push(z.map((v,j)=>v-mean[j]));
   }
   const size=samples.length;
   const scale=ar(n,i=>Math.max(.01,Math.sqrt(P.avg(samples.map(z=>z[i]**2)))));
   const M=ar(n,i=>ar(n+1,j=>i===j?.05*size:0));
   for(const z of samples){
     const row=ar(n,i=>z[i]/scale[i]).concat(z[n]);
     for(let i=0;i<n;i++)for(let j=0;j<=n;j++)M[i][j]+=row[i]*row[j];
   }
   for(let i=0;i<n;i++){
     const d=M[i][i];for(let j=i;j<=n;j++)M[i][j]/=d;
     for(let k=0;k<n;k++)if(k!==i){
       const b=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=b*M[i][j];
     }
   }
   return ar(n,i=>M[i][n]/scale[i]);
 });
}
function train(){
 const all=ar(24,i=>A.read('learn_practice_'+i+'.jsonl')).flat();
 if(all.length!==96||all.some((h,i)=>h.id!==12100+i||h.rows.length!==16||h.rows.some(r=>r.samples.length!==12||r.samples.some(v=>v.length!==20||!v.every(Number.isFinite)))))throw Error('training panel');
 return {full:fit(all,19),short:fit(all.slice(0,24),19),blind:fit(all,6),pooled:fit(all,19,true),
   ms:all.reduce((s,v)=>s+v.ms,0),states:96*16,forks:96*16*12};
}
if(require.main===module)console.log(JSON.stringify(train(),null,1));
module.exports={fit,train};
