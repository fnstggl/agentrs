'use strict';
const A=require('./internal_panel.cjs'),S=require('./switch_source.cjs'),H=require('./switch_host.cjs'),
 P=require('./prior.cjs'),R=require('./rewire.cjs'),J=require('./joint.cjs'),assert=require('node:assert/strict'),T=require('./temporal.cjs');
function trial(h){
 const start=Date.now(),{p,cases,key}=H.family(h.id),s=S.source(h,key,p);
 const q=J.compile(s),wrong=J.compile(s,'foreign');
 const base=T.ar(8),ids=T.ar(16),all=T.ar(24);
 const results=cases.map((w,i)=>{
   const initial=w.replies.slice(0,8),ys=w.replies.slice(0,16);
   const cross=initial.concat(cases[i?3-i:1].replies.slice(8,16));
   const before=q.rank(base,initial),live=q.rank(ids,ys),sham=q.rank(ids,ys);
   assert.deepEqual(sham,live);
   const alt=wrong.rank(ids,ys),replay=q.rank(base.concat(base),initial.concat(initial)),swap=q.rank(ids,cross);
   const choice={initial:before.joint[0][0],joint:live.joint[0][0],ordinary:live.plain[0][0],
      foreign:alt.joint[0][0],swapped:swap.joint[0][0],replay:replay.joint[0][0],early:before.plain[0][0]};
   assert.deepEqual(q.trees[choice.ordinary],R.compare(s.tree,s.smooth,s.models,p.X.concat(p.offers.slice(0,16)),p.y.concat(ys)).best);
   const models={};
   for(const j of new Set(Object.values(choice)))models[j]=J.exportGraph(s,q.trees[j],ids,ys);
   const restored=J.exportGraph(s,q.trees[sham.joint[0][0]],ids,ys);
   const losses={},cost={};
   for(const x of [ids,all]){
      const y=w.replies.slice(0,x.length),z={};
      for(const [j,m] of Object.entries(models))z[j]=J.refit(m,p,x,y,w.query);
      assert.deepEqual(z[choice.joint],J.refit(restored,p,x,y,w.query));
      const loss=losses[x.length+8]={};
      for(const [k,j] of Object.entries(choice))loss[k]=P.avg(z[j].map((a,l)=>(a-w.truth[l])**2));
      loss.mix=P.avg(z[choice.joint].map((a,l)=>((a+z[choice.ordinary][l])*.5-w.truth[l])**2));
   }
   for(const [j,m] of Object.entries(models))cost[j]=m.reduce((sum,a)=>sum+a.entries.reduce((t,e)=>t+(e.j?10:1),0),0);
   const truth=q.trees.findIndex(t=>JSON.stringify(t)===JSON.stringify(w.tree));
   return {choice,truth,losses,cost,lead:live.joint.slice(0,2),simple:live.plain.slice(0,2)};
 });
 return {id:h.id,results,prior:s.tree,paths:q.paths,ms:Date.now()-start};
}
module.exports={trial};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
