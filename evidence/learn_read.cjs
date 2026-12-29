'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function read(panel){
 const records=s=>ar(24,i=>A.read(s+'_'+(24*panel+i)+'.jsonl')).flat();
 const R=records('learnscore'),history=records('learnbase'),src=records('learnsrc');
 for(const records of [R,history,src])if(records.length!==96||records.some((v,i)=>v.id!==16100+panel*1000+i))throw Error('id');
 const arms=Object.keys(R[0].related),rand=P.rng(84005),ids=Uint8Array.from({length:960000},(_,i)=>4*Math.floor(rand()*24)+i%4);
 function pair(v){
   if(!v.every(Number.isFinite))throw Error('loss');
   const z=new Float64Array(10000);
   for(let i=0,k=0;i<z.length;i++){
     let s=0;for(let j=0;j<96;j++)s+=v[ids[k++]];z[i]=s/96;
   }
   z.sort();
   return {gain:P.avg(v),lo:z[250],hi:z[9749],wins:v.filter(x=>x>1e-10).length,losses:v.filter(x=>x< -1e-10).length,
     withoutMax:(P.avg(v)*96-Math.max(...v))/95};
 }
 const sum=a=>a.reduce((s,v)=>s+v.ms,0);
 const out={panel,ms:{history:sum(history),source:sum(src),total:sum(R)},maxRestartDiff:0};
 for(const k of ['related','foreign','both']){
   const p=out[k]={means:{},over:{}},measure=f=>R.map(r=>k==='both'?(f(r.related)+f(r.foreign))/2:f(r[k]));
   const m=f=>P.avg(measure(f));
   for(const a of arms){
     const q=p.means[a]={};
     for(const n of a==='passive'?[1,2,4,8]:[1,2,4]){
       const v=q[n]={loss:m(t=>t[a].score[n].loss),reuse:m(t=>t[a].score[n].reuse),wire:m(t=>+t[a].score[n].wiring),site:m(t=>+t[a].score[n].site)};
       if(n>=4){
         v.refit=m(t=>t[a].score[n].refit);
         out.maxRestartDiff=Math.max(out.maxRestartDiff,...measure(t=>Math.abs(t[a].score[n].loss-t[a].score[n].restart)));
         if('ensemble' in R[0].related[a].score[n])v.ensemble=m(t=>t[a].score[n].ensemble);
       }
     }
     q.strength=ar(a==='passive'?8:4,i=>m(t=>t[a].intensity[i]));
     if(a!=='full')p.over[a]=Object.fromEntries(['loss','refit'].map(u=>[u,pair(measure(t=>t[a].score[4][u]-t.full.score[4][u]))]));
   }
   for(const [name,a,n,u] of [['passive8','passive',8,'loss'],['ensemble8','passive',8,'ensemble'],['ensemble4','passive',4,'ensemble'],['selfAverage','full',4,'ensemble']]){
     p.over[name]=pair(measure(t=>t[a].score[n][u]-t.full.score[4].loss));
   }
 }
 const o=out.both.over,safe=['related','foreign'].every(k=>out[k].over.passive.loss.lo>-.01);
 out.acquisition=safe&&o.passive.loss.lo>0&&o.passive.refit.lo>0&&o.wire.loss.lo>0;
 out.morePractice=o.short.loss.lo>0;
 out.stages=o.pooled.loss.lo>0;
 out.feedback=o.blind.loss.lo>0&&o.guess.loss.lo>0;
 out.fourOverEight=o.passive8.lo>0&&o.ensemble8.lo>0;
 return out;
}
if(require.main===module)console.log(JSON.stringify(process.argv.length>2?read(+process.argv[2]):[read(0),read(1)],null,1));
module.exports={read};
