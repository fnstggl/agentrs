'use strict';
const fs=require('node:fs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
function read(){
 const a=T.ar(24,i=>fs.readFileSync(__dirname+'/path_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
 if(a.length!==96||a.some((h,j)=>h.id!==j+100))throw Error('history count');
 return a;
}
function analyze(H){
 const u=P.rng(330937),n=H.length,boot=T.ar(10000,()=>T.ar(n,()=>Math.floor(n*u())));
 function contrast(x,y){
   const d=x.map((v,i)=>v-y[i]),b=boot.map(ids=>P.avg(ids.map(i=>d[i]))).sort((a,b)=>a-b);
   const q=p=>{const k=p*(b.length-1),j=Math.floor(k);return b[j]+(k-j)*(b[j+1]-b[j])};
   const lo=q(.025),hi=q(.975),omit=P.avg(d.slice().sort((a,b)=>a-b).slice(0,-1));
   return {mean:P.avg(d),lo,hi,omit,positive:Math.min(lo,omit)>0};
 }
 function panel(k){
   const report={},raw={},delta={};
   for(const a of ['empty','sensor','marginal','early','shuffle','mislead','best','fixed','all']){
     const v=H.map(h=>h[k].out[a]),loss=T.ar(6,i=>v.map(s=>i===5?s.common:s.loss[i]));
     const early=v.map(s=>P.avg(s.loss.slice(0,3)));
     report[a]={means:loss.map(P.avg),early:P.avg(early),reached:loss.map(r=>r.filter(z=>z<=.01).length)};
     raw[a]={early,loss};
   }
   for(const a of Object.keys(raw))if(a!=='all')delta[a]={early:contrast(raw[a].early,raw.all.early),
     curve:raw[a].loss.map((v,i)=>contrast(v,raw.all.loss[i]))};
   const fixed=contrast(raw.empty.early,raw.fixed.early);
   const less=contrast(raw.empty.loss[2],raw.all.loss[1]);
   return {report,delta,fixed,less,transfer:['empty','sensor','marginal','early','shuffle','mislead'].every(a=>delta[a].early.positive)&&fixed.positive};
 }
 return {linked:panel('linked'),independent:panel('independent'),ms:H.reduce((s,v)=>s+v.ms,0),
  unique:H.reduce((s,v)=>s+v.linked.unique+v.independent.unique,0)};
}
module.exports={read,analyze};
if(require.main===module)console.log(JSON.stringify(analyze(read()),null,2));
