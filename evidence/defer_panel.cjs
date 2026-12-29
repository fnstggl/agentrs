'use strict';
// Preserve both executable candidates at 16, predict observations
// 17 to 24, then decide. No search or weight from a future question.
const A=require('./internal_panel.cjs'),V=require('./hinge_panel.cjs'),P=require('./prior.cjs'),
 S=require('./switch_source.cjs'),H=require('./switch_host.cjs'),L=require('./adapt_panel.cjs'),
 R=require('./rewire_check.cjs'),assert=require('node:assert/strict'),C=require('./exceptions.cjs'),
 G=require('./retain.cjs'),T=require('./temporal.cjs');
function exportPair(s,y){
 const d=R.propose(s,y);
 return [d.chosen,d.first.best].map(tree=>{
    const models=['original','full'].map(n=>{
      const e=V.build({...s,tree},n),state=e.e.infer(T.ar(16),s.p.y.concat(y),e.w);
      return e.pack(G.roster(state.posterior,state.best));
    });
    return {tree,models};
 });
}
function deploy(artifact,p,y,Q){
 const X=p.X.concat(p.offers.slice(0,y.length)),Y=p.y.concat(y);
 const [a,b]=artifact.models.map(m=>C.refit(m,X,Y,Q).z);
 return a.map((v,i)=>(v+b[i])*.5);
}
// Positive excess means the second, less conservative program fits better.
// Also calculate an expected loss with bounded influence per observation.
function decide(v,y){
 const excess=y.map((r,i)=>(r-v[0][i])**2-(r-v[1][i])**2);
 const mass=P.avg(excess.map((d,i)=>Math.tanh(d/(.003+(v[0][i]-v[1][i])**2))));
 return {plain:+(P.avg(excess)>0),vote:+(mass>0),mass};
}
function trial(h,original){
 const t=Date.now(),{p,key,cases}=H.family(h.id),s=S.source(h,key,p);
 assert.equal(original.id,h.id);
 const results=cases.map((w,i)=>{
   const base=w.replies.slice(0,8);
   const exports=exportPair(s,base);
   const v=exports.map(a=>deploy(a,p,base,p.offers.slice(8,16)));
   const y=w.replies.slice(8,16),cross=cases[i===0?1:3-i].replies.slice(8,16);
   const own=decide(v,y),fake=decide(v,cross),restore=decide(v,w.replies.slice(8,16));
   assert.deepEqual(own,restore);
   const weights={live:0,best:1,mix:.5,plain:own.plain,vote:own.vote,swapped:fake.plain,swappedVote:fake.vote};
   const repeated=decide(exports.map(a=>deploy(a,p,base,p.offers.slice(0,8))),base);
   weights.replay=repeated.plain;weights.replayVote=repeated.vote;
   const accuracy=exports.map(a=>JSON.stringify(a.tree)===JSON.stringify(w.tree));
   const losses={};
   for(const n of [16,24]){
      const pred=exports.map(a=>deploy(a,p,w.replies.slice(0,n),w.query));
      const loss=losses[n+8]={};
      for(const [name,z] of Object.entries(weights)){
         loss[name]=P.avg(w.truth.map((b,j)=>((1-z)*pred[0][j]+z*pred[1][j]-b)**2));
      }
      if(n===24){
         assert.equal(loss.live,original.worlds[i].out.live.loss[1]);
         assert.equal(loss.best,original.worlds[i].out.best.loss[1]);
      }
   }
   return {v,y,base,weights,accuracy,losses,different:JSON.stringify(exports[0].tree)!==JSON.stringify(exports[1].tree)};
 });
 return {id:h.id,results,ms:Date.now()-t};
}
for(const f of process.argv.slice(2)){
 const old=A.read(f.replace('switchbase_','switch_'));
 for(const [i,h] of A.read(f).entries())console.log(JSON.stringify(trial(h,old[i])));
}
