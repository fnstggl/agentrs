'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs');
function read(panel){
 const rows=A.read('design_revision.jsonl').filter(r=>Math.floor(r.block/24)===panel);
 const all=rows.flatMap(r=>r.out);
 if(all.length!==96||all.some((r,i)=>r.id!==14100+1000*panel+i))throw Error('id');
 const rng=P.rng(84005),indices=Uint8Array.from({length:960000},(_,j)=>Math.floor(rng()*24)*4+j%4);
 const out={panel,ms:rows.reduce((s,q)=>s+q.ms,0)};
 for(const key of ['related','foreign','both']){
   const o=out[key]={};
   const values=f=>all.map(q=>key==='both'?(f(q.related)+f(q.foreign))/2:f(q[key]));
   o.zero=P.avg(values(q=>+q.zero));o.prob=P.avg(values(q=>q.p));
   for(const n of [12,16])for(const k of [0,1]){
     const arms=o[n+(k?'_refit':'_live')]={};
     for(const a of ['freeze','site','wiring','both']){
       const x=values(q=>q[n][a][k]),gain=values(q=>q[n].freeze[k]-q[n][a][k]);
       const z=new Float64Array(10000);
       for(let i=0,j=0;i<z.length;i++){
         let sum=0;for(let h=0;h<96;h++)sum+=gain[indices[j++]];
         z[i]=sum/96;
       }
       z.sort();
       arms[a]={mean:P.avg(x),gain:P.avg(gain),ci:[z[250],z[9749]],wins:gain.filter(t=>t>1e-10).length,losses:gain.filter(t=>t< -1e-10).length};
     }
   }
 }
 return out;
}
if(require.main===module)console.log(JSON.stringify([read(0),read(1)],null,1));
module.exports={read};
