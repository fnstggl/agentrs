'use strict';
const fs=require('node:fs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
const {ar}=T;
function read(prefix='transit',start=100){
 const a=ar(24,i=>fs.readFileSync(__dirname+'/'+prefix+'_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
 if(a.length!==96||a.some((h,j)=>h.id!==j+start))throw Error('history order');
 return a;
}
function compare(n,seed=991305){
 const u=P.rng(seed),boot=ar(10000,()=>ar(n,j=>2*Math.floor(n/2*u())+j%2));
 return (a,b)=>{
   const d=a.map((v,i)=>v-b[i]);
   if(d.length!==n||d.some(x=>!Number.isFinite(x)))throw Error('invalid');
   const s=boot.map(ids=>P.avg(ids.map(i=>d[i]))).sort((a,b)=>a-b);
   const lo=s[249],hi=s[9750],omit=(P.avg(d)*n-Math.max(...d))/(n-1);
   const phase=P.avg(d.filter((_,i)=>!(i%2))),limit=P.avg(d.filter((_,i)=>i%2));
   return {mean:P.avg(d),lo,hi,omit,phase,limit,positive:Math.min(lo,omit,phase,limit)>0};
 };
}
function analyze(H){
 const gap=compare(H.length);
 function panel(k){
   const report={},raw={},delta={};
   for(const a of ['empty','role','lookup','sum','perm','two','cross','fixed','all']){
     const v=H.map(h=>h[k].out[a]),loss=ar(5,i=>v.map(s=>s.loss[i])),refit=ar(5,i=>v.map(s=>s.refits[i]));
     const early=v.map(s=>P.avg(s.loss.slice(0,3)));
     report[a]={means:loss.map(P.avg),refit:refit.map(P.avg),early:P.avg(early),reached:loss.map(r=>r.filter(z=>z<=.01).length)};
     raw[a]={early,loss,refit};
   }
   for(const a of Object.keys(raw))if(a!=='all')delta[a]={early:gap(raw[a].early,raw.all.early),
     curve:raw[a].loss.map((v,i)=>gap(v,raw.all.loss[i])),refit:raw[a].refit.map((v,i)=>gap(v,raw.all.refit[i]))};
   const fixed=gap(raw.empty.early,raw.fixed.early);
   const less=gap(raw.empty.loss[2],raw.all.loss[1]);
   const transfer=['empty','role','lookup','two','cross'].every(a=>delta[a].early.positive)&&fixed.positive;
   return {report,delta,fixed,less,transfer,complex:transfer&&delta.sum.early.positive&&delta.perm.early.positive};
 }
 return {linked:panel('linked'),independent:panel('independent'),summedMs:ar(3,j=>H.reduce((s,v)=>s+v.times[j],0)),
  unique:H.reduce((s,v)=>s+v.linked.unique+v.independent.unique,0)};
}
module.exports={read,compare,analyze};
if(require.main===module)console.log(JSON.stringify(analyze(read()),null,2));
