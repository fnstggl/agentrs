'use strict';
const fs=require('node:fs'),J=require('./pursue_fit.cjs'),T=require('./temporal.cjs');
function policy(feature,cut){
 return {choices:T.ar(4,()=>({feature,cut,low:true,high:false}))};
}
// Optimize one transferable threshold over full trajectories. A new rule
// must work across all stages including the initially ambiguous state.
function fit(rows,feature){
 let best=Infinity,r;
 for(let i=0;i<=48;i++){
    const cut=.01*2**((i-24)/4);
    let value=0;
    for(const v of rows){
      let n=0;
      while(n<4&&v.states[n][feature]>cut)n++;
      value+=v.scores[n]+J.price*n;
    }
    if(value<best){best=value;r=policy(feature,cut)}
 }
 return {...r,training:best/rows.length};
}
function build(a){
 const rows=a.flatMap(v=>[v.out.linked,v.out.independent]),old=require('./pursue_rules.json');
 if(a.length!==96||a.some((v,j)=>v.id!==j+100))throw Error('archive');
 let changes=0,maxDiff=0;
 const prior=fs.readFileSync(__dirname+'/pursue_practice.jsonl','utf8').trim().split('\n').map(JSON.parse);
 for(let i=0;i<a.length;i++)for(const k of ['linked','independent']){
   const p=prior[i].out[k],q=a[i].out[k];
   if(p.trace.some((v,j)=>v[0]!==q.trace[j][0]))changes++;
   for(let j=0;j<5;j++)maxDiff=Math.max(maxDiff,Math.abs(p.scores[j]-q.scores[j]));
 }
 return {crossRuntime:{changes,maxDiff},price:J.price,models:{...old.models,threshold:fit(rows,2),raw:fit(rows,10),
    skeptical:fit(rows,11),robust:fit(rows,12),prior:policy(12,.01),
    early:fit(rows.slice(0,48),12),wrong:fit(rows.map((v,i)=>({...v,scores:rows[(i+47)%rows.length].scores})),12)}};
}
module.exports={build,fit,policy};
if(require.main===module)console.log(JSON.stringify(build(fs.readFileSync(__dirname+'/imagine_practice.jsonl','utf8').trim().split('\n').map(JSON.parse)),null,2));
