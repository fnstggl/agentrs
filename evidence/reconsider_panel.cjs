'use strict';
const P=require('./prior.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 J=require('./probe.cjs'),Z=require('./probe_panel.cjs'),T=require('./temporal.cjs'),
 D=require('./moment_trial.cjs'),I=require('./internal.cjs'),fs=require('node:fs');
const {ar}=T;
const R=require('./reconsider.cjs'),U=require('./pursue.cjs'),A=require('./internal_panel.cjs');
function source(h){
 const m=J.infer(h.past.map(v=>W.world(v.i).practice[0])),prior=Z.world(h.id,false);
 const op=J.run(m,'adapt',prior.meter(),[],5).models[4];
 const gate=Z.switchPart(F.indices(h.id)[8].i);
 const v=h.linked.arms.adapt5,tree=v.trees[4],base={tree,ops:[op,gate]};
 const X=prior.p.X.concat(v.trace.map(t=>prior.p.offers[t[0]])),y=prior.p.y.concat(v.trace.map(t=>t[3]));
 if(v.trace.some(([j,,,a])=>a!==prior.w.replies[j])||y.length!==12)throw Error('source');
 return {base,old:{X,y},memory:U.remember(h.past.map(v=>v.tree)).mix};
}
// Shift the response to one sensor to a different time. Preserve the
// settings and noise, and use the same relabeling on independent queries.
function trials(id,shift){
 const h=A.experiment(id,4271803);
 if(!shift)return h;
 const r=P.rng(127422+id*7),s=Math.floor(4*r()),t=1+Math.floor(2*r());
 const move=x=>x.map((v,j)=>j<12&&j%4===s?x[(j+12-4*t)%12]:v);
 const remap=f=>typeof f==='number'?(f%4===s?(f+4*t)%12:f):[f[0],remap(f[1]),remap(f[2])];
 h.p.X=h.p.X.map(move);h.p.offers=h.p.offers.map(move);
 h.hidden=remap(h.hidden);
 for(const w of Object.values(h.worlds))w.query=w.query.map(move);
 return h;
}
function trial(h){
 const t0=Date.now(),{base,old,memory}=source(h),t1=Date.now(),arch=R.prior(base.ops,old,memory),t2=Date.now();
 function one(shift){
   const {p,worlds,hidden}=trials(h.id,shift);
   const trees=R.choose(base,arch,p),cache=new Map(),record={};
   for(const [a,tree] of Object.entries(trees)){
     const b={tree,ops:base.ops},key=JSON.stringify(tree);
     // All arms with identical programs and outputs make identical purchases.
     if(cache.has(key)){record[a]=cache.get(key);continue}
     const live=I.compile(b,p),cases={};
     for(const k of ['middle','deep','stable']){
       const w=worlds[k],v=live.solve(j=>w.replies[j]);
       cases[k]={...A.grade(b,p,w,live,v),ids:v.trace.map(t=>t[0]),edit:v.edits[8]};
     }
     record[a]={tree,cases};cache.set(key,record[a]);
   }
   return {record,hidden,unique:cache.size};
 }
 const steady=one(false),changed=one(true);
 return {id:h.id,steady,changed,times:[t1-t0,t2-t1,Date.now()-t2]};
}
module.exports={source,trials,trial};
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h)));
