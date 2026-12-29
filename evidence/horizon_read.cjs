'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
const buyers=['now','later','early','selective','impact','fixed'];
const metrics=['strength','first','now','refit','forced'];
const rounds=10000,n=96,seed=84005;
function draws(){
 const r=P.rng(seed);
 return Uint8Array.from({length:n*rounds},(_,j)=>Math.floor(r()*24)*4+j%4);
}
function paired(v,index){
 const means=new Float64Array(rounds);
 for(let i=0,k=0;i<rounds;i++){
   let s=0;
   for(let j=0;j<n;j++)s+=v[index[k++]];
   means[i]=s/n;
 }
 means.sort();
 const w=v.filter(x=>x>1e-10).length,l=v.filter(x=>x< -1e-10).length;
 return {gain:P.avg(v),ci:[means[250],means[9749]],wins:w,losses:l,ties:n-w-l,
   withoutMax:(P.avg(v)*n-Math.max(...v))/(n-1)};
}
function run(panel='exam'){
 if(!['exam','fresh'].includes(panel))throw Error('panel');
 const start=panel==='exam'?10100:11100;
 const r=ar(24,i=>A.read('horizon_'+panel+'_'+i+'.jsonl')).flat(),index=draws();
 if(r.length!==n||r.some((q,j)=>q.id!==start+j))throw Error('missing or duplicate history');
 const out={panel,n,seed,rounds,ms:r.reduce((s,q)=>s+q.ms,0)};
 for(const q of r)for(const a of buyers){
   const v=q.related[a],w=q.foreign[a];
   if(v.ids[0]!==w.ids[0]||v.strength!==w.strength||v.pred[0]!==w.pred[0])throw Error('history mismatch');
   for(const z of [v,w]){
     if(!metrics.every(m=>Number.isFinite(z[m]))||!z.ids.every(i=>Number.isInteger(i)&&i>=0&&i<24)||new Set(z.ids).size!==2)throw Error('bad data');
     if(z.ids[0]===q[z===v?'related':'foreign'].later.ids[0]&&
        JSON.stringify(z)!==JSON.stringify(q[z===v?'related':'foreign'].later))throw Error('unmatched continuation');
   }
 }
 for(const t of ['related','foreign']){
   const means={},over={};
   for(const a of buyers){
     means[a]=Object.fromEntries(metrics.map(m=>[m,P.avg(r.map(q=>q[t][a][m]))]));
     means[a].reused=r.filter(q=>q[t][a].odds>0).length;
     if(a==='later')continue;
     over[a]={changed:r.filter(q=>q[t][a].ids[0]!==q[t].later.ids[0]).length};
     for(const m of metrics)over[a][m]=paired(r.map(q=>(q[t][a][m]-q[t].later[m])*(m==='strength'?-1:1)),index);
   }
   out[t]={means,over};
 }
 const win=a=>['now','refit'].every(m=>out.related.over[a][m].ci[0]>0);
 const safe=a=>['now','refit'].every(m=>out.foreign.over[a][m].ci[0]>-.01);
 out.primary=win('now')&&safe('now')&&out.related.over.now.strength.ci[0]>0;
 out.beatsImpact=win('impact')&&safe('impact');
 return out;
}
if(require.main===module)console.log(JSON.stringify(run(process.argv[2]),null,1));
module.exports={run};
