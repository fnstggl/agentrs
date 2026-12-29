'use strict';
const U=require('./polarity_trust.cjs');
const W=require('./polarity.cjs'),H=require('./polarity_host.cjs'),B=require('./polarity_device.cjs'),
 G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),
 S=require('./switch_source.cjs'),A=require('./internal_panel.cjs'),assert=require('node:assert/strict');
function memory(history,mixed){
 const at=n=>W.learn(history.slice(0,n));
 const {best,once,single,spectral}=at(256);
 return {full:best,once,single,spectral,blank:[[0,1]],four:at(4).best,sixteen:at(16).best,
         early:at(64).best,mixed:W.learn(mixed).best};
}
function trial(h){
 const t=Date.now(),context=H.stream(h.id),rules=memory(context.practice,context.mixed);
 const {p,cases,key}=B.family(h.id,context),s=S.source(h,key,p);
 const X=p.X.concat(p.offers),d=cases[0],alt=cases[1],Q=d.query;
 const loss=(pred,target)=>P.avg(pred.map((v,j)=>(v-target[j])**2));
 const out={id:h.id,type:context.type,arms:{},acc:{},trace:null};
 const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 function grade(k,graph,at,target=d){
   const L=out.arms[k]={};
   const all=at.concat(ar(32).filter(i=>!at.includes(i)));
   const y=p.y.concat(target.replies);
   for(const n of [16,32]){
     const ix=all.slice(0,n);
     const z=U.fit(graph,ix.map(i=>X[i]),ix.map(i=>y[i]),Q);
     L[n]=loss(z,target.truth);
   }
   L.tree=eq(graph.tree,target.tree);L.site=graph.site===target.site;L.keep=graph.site===0;
 }
 function solve(m,k,target=d,ids=ar(8),replies=target.replies,noEdit=false){
   const r=G.investigate(m,p,j=>replies[j],ids,noEdit);
   grade(k,r.graph,r.at,target);return r;
 }
 let marginal;
 for(const [k,rule] of Object.entries(rules)){
   const m=G.compile(s,rule),r=solve(m,k);
   const prior=G.posterior(m,ar(8),p.y);
   const vals=ar(24,j=>prior.forecast(j).slice(1,3)).flat();
   if(!marginal)marginal=vals;
   assert.ok(vals.every((v,i)=>Math.abs(v-marginal[i])<1e-10));
   const a=ar(3,n=>{
     const st=G.posterior(m,ar(n+8),p.y.concat(d.replies.slice(0,n)));
     const pred=ar(16,j=>st.forecast(j+8)[1]);
     return loss(pred,d.replies.slice(8));
   });
   out.arms[k].probe=a;
   out.acc[k]=.5+Math.abs(P.avg(context.test.map(x=>context.hidden(x)*W.run(rule,x))))/2;
   if(k==='full'){
     const live=solve(m,'active',d,null),order=live.at.slice(8).map(j=>j-8);
     const open=ar(24).sort((a,b)=>prior.forecast(b)[2]-prior.forecast(a)[2]||a-b).slice(0,8);
     const upfront=solve(m,'upfront',d,open);
     const swapped=solve(m,'cross',d,order,cases[2].replies);
     const restored=solve(m,'restore',d,order);
     assert.deepEqual(restored,live);assert.deepEqual(out.arms.restore,out.arms.active);
     delete out.arms.restore;
     out.trace=live.trace;out.work=live.work;
     out.rule=rule;out.live=[live.graph.tree,live.graph.site];out.cross=[swapped.graph.tree,swapped.graph.site];
     solve(m,'scratch',d,ar(8),d.replies,true);
     solve(m,'foreign',alt);solve(m,'foreignScratch',alt,ar(8),alt.replies,true);
     const distant=solve(m,'foreignActive',alt,null);
     for(const [tag,trial,target] of [['own',live,d],['away',distant,alt],['fixed',r,d],['upfront',upfront,d],['cross',swapped,d]]){
       const u=U.decide(m,trial.trace,p);
       if(u.odds>0)assert.deepEqual(u.chosen,trial.graph);
       out[tag+'Odds']=u.odds;
       grade(tag+'Select',u.chosen,trial.at,target);
       grade(tag+'Blind',u.blind,trial.at,target);
     }
     const replay=G.posterior(m,ar(8).concat(ar(8)),p.y.concat(p.y));
     grade('replay',replay.graph,live.at);
     
     const restart=G.posterior(m,ar(32),p.y.concat(d.replies));
     grade('restart',restart.graph,ar(32));delete out.arms.restart[16];
   }
   if(['spectral','mixed','early','once','four','sixteen'].includes(k)){
     const live=solve(m,k+'Active',d,null);
     const u=U.decide(m,live.trace,p);
     grade(k+'Select',u.chosen,live.at);
     if(k==='spectral'||k==='mixed'){
       const away=solve(m,k+'Away',alt,null);
       grade(k+'Reject',U.decide(m,away.trace,p).chosen,away.at,alt);
     }
   }
 }
 out.ms=Date.now()-t;
 return out;
}
module.exports={memory,trial};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
