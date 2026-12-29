'use strict';
const fs=require('node:fs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
function read(){
 const a=T.ar(24,i=>fs.readFileSync(__dirname+'/decide_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
 if(a.length!==96||a.some((h,j)=>h.id!==j+300))throw Error('history count');
 return a;
}
function analyze(H){
 const u=P.rng(331127),n=H.length,boot=T.ar(10000,()=>T.ar(n,()=>Math.floor(n*u())));
 function contrast(x,y){
   const d=x.map((v,i)=>v-y[i]),b=boot.map(ids=>P.avg(ids.map(i=>d[i]))).sort((a,b)=>a-b);
   const q=p=>{const k=p*(b.length-1),j=Math.floor(k);return b[j]+(k-j)*(b[j+1]-b[j])};
   const lo=q(.025),hi=q(.975),omit=P.avg(d.slice().sort((a,b)=>a-b).slice(0,-1));
   return {mean:P.avg(d),lo,hi,omit,positive:Math.min(lo,omit)>0};
 }
 const raw={},report={},compare={};
 for(const k of ['linked','independent']){
   raw[k]={};report[k]={};
   for(const a of ['empty','all','equal','test','early','crossed','fixed','full']){
     const v=H.map(h=>h[k].out[a]),loss=T.ar(6,i=>v.map(s=>i===5?s.common:s.loss[i]));
     const early=v.map(s=>P.avg(s.loss.slice(0,3)));
     const after=v.map(s=>P.avg(s.loss.slice(1)));
     report[k][a]={means:loss.map(P.avg),early:P.avg(early),after:P.avg(after),
       warm:T.ar(5,i=>v.filter(r=>r.decisions[i][1]===1).length)};
     raw[k][a]={early,after,loss};
   }
 }
 const arr=(k,a,z)=>typeof z==='number'?raw[k][a].loss[z]:raw[k][a][z];
 const both=a=>arr('linked',a,'after').map((v,i)=>(v+arr('independent',a,'after')[i])/2);
 for(const a of ['empty','all','equal','test','early','crossed','fixed']){
   compare[a]={both:contrast(both(a),both('full'))};
   for(const k of ['linked','independent'])compare[a][k]=['early','after',4,5].map(z=>contrast(arr(k,a,z),arr(k,'full',z)));
 }
 const transfer=compare.empty.linked[0].positive;
 const safe=compare.empty.independent.slice(2).every(v=>v.lo>-.01);
 const learned=['empty','all','equal','test','early','crossed'].every(a=>compare[a].both.positive);
 return {report,compare,transfer,safe,learned,ms:H.reduce((s,v)=>s+v.ms,0),unique:H.reduce((s,v)=>s+v.linked.unique+v.independent.unique,0)};
}
module.exports={read,analyze};
if(require.main===module)console.log(JSON.stringify(analyze(read()),null,2));