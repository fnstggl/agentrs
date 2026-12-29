'use strict';
const A=require('./internal_panel.cjs'),V=require('./hinge_panel.cjs'),P=require('./prior.cjs'),
 S=require('./switch_source.cjs'),H=require('./switch_host.cjs'),L=require('./adapt_panel.cjs'),
 R=require('./rewire_check.cjs'),assert=require('node:assert/strict');
function trial(h){
 const t=Date.now(),{p,key,kind,cases,which}=H.family(h.id);
 const s=S.source(h,key,p);
 const decisions=cases.map(w=>R.propose(s,w.replies.slice(0,8)));
 const code=t=>JSON.stringify(t);
 const programs=new Map();
 const worlds=cases.map((w,i)=>{
   const own=decisions[i],other=decisions[i===0?1:3-i];
   const restored=R.propose(s,w.replies.slice(0,8));
   assert.deepEqual(restored,own);
   const rules={kept:s.tree,initial:own.first.tree,live:own.chosen,cross:other.chosen,
     restored:restored.chosen,best:own.first.best};
   const out={},cache=new Map();
   for(const [arm,tree] of Object.entries(rules)){
      const id=code(tree);
      if(!programs.has(id))programs.set(id,['original','full'].map(name=>V.build({...s,tree},name)));
      if(!cache.has(id)||arm==='restored'){
         const result=programs.get(id).map(eng=>L.evaluate(eng,p,w,w.replies));
         const pred=['early','late'].map(t=>result[0][t].robust.map((v,j)=>(v+result[1][t].robust[j])/2));
         if(arm==='restored')assert.deepEqual(pred,cache.get(id).pred);
         cache.set(id,{pred,loss:pred.map(z=>P.avg(z.map((v,j)=>(v-w.truth[j])**2))),roster:result.map(x=>[x.best,x.list])});
      }
      const {loss,roster}=cache.get(id);
      out[arm]={loss,roster,correct:id===code(w.tree),changed:id!==code(s.tree)};
   }
   return {truth:w.tree,own,out};
 });
 return {id:h.id,key,kind,which,start:s.tree,worlds,ms:Date.now()-t};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
