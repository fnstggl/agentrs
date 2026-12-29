'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function read(panel){
 if(![0,1].includes(panel))throw Error('panel');
 const load=prefix=>ar(24,i=>A.read(prefix+'_'+(panel*24+i)+'.jsonl')).flat();
 const r=load('orientation'),base=load('gatebase'),src=load('gate_src'),n=r.length;
 for(const items of [r,base,src])if(items.length!==96||items.some((q,i)=>q.id!==12100+1000*panel+i))throw Error('incomplete');
 const rng=P.rng(84005),ix=Uint8Array.from({length:10000*n},(_,j)=>Math.floor(rng()*24)*4+j%4);
 const summs=a=>a.reduce((s,q)=>s+q.ms,0);
 const out={panel,n,ms:{history:summs(base),source:summs(src),test:summs(r)}};
 function effect(v){
   if(v.length!==n||!v.every(Number.isFinite))throw Error('measurement');
   const m=new Float64Array(10000);
   for(let i=0,h=0;i<m.length;i++){
     let s=0;for(let j=0;j<n;j++)s+=v[ix[h++]];
     m[i]=s/n;
   }
   m.sort();return {gain:P.avg(v),lo:m[250],hi:m[9749],wins:v.filter(x=>x>1e-10).length,losses:v.filter(x=>x< -1e-10).length,
     omitLargest:(P.avg(v)*n-Math.max(...v))/(n-1)};
 }
 for(const kind of ['related','foreign','both']){
   const get=f=>r.map(q=>kind==='both'?(f(q.related)+f(q.foreign))/2:f(q[kind]));
   const branch=out[kind]={};
   for(const t of [2,4,8]){
     const arms=['soft','hard','half','original',...(t===8?['cross']:[])];
     const measures=branch[t]={};
     for(const [i,key] of ['live','refit'].entries()){
       const m=measures[key]={};
       const funcs=Object.fromEntries(arms.map(a=>[a,q=>q[t][a][i]]));
       if(!i)funcs.ensemble=q=>q[t].ensemble;
       else {funcs.restart=q=>q.restart;funcs.ensembleRestart=q=>q.restartEnsemble}
       const mean=m.mean={},over=m.over={};
       for(const [arm,f] of Object.entries(funcs)){
         mean[arm]=P.avg(get(f));
         if(arm!=='soft')over[arm]=effect(get(q=>f(q)-funcs.soft(q)));
       }
       const probability=q=>q[t][i?'prob32':'prob'];
       m.reuse=P.avg(get(probability));m.hardRate=P.avg(get(q=>+(probability(q)>.5)));
     }
   }
 }
 const b=out.both[2];
 out.mechanism=b.live.over.hard.lo>0;
 out.promote=out.mechanism&&b.live.over.original.lo>0&&b.live.over.half.lo>0&&b.refit.over.original.lo>0&&
   [out.related,out.foreign].every(q=>['live','refit'].every(t=>q[2][t].over.original.lo>-.01));
 return out;
}
if(require.main===module)console.log(JSON.stringify([read(0),read(1)],null,1));
module.exports={read};
