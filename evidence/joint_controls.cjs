'use strict';
// Post-hoc alternatives to the displaced prior. Preserve all discovery
// paths and the later learned solver, change only the ranker's grammar.
const A=require('./internal_panel.cjs'),S=require('./switch_source.cjs'),H=require('./switch_host.cjs'),
 J=require('./joint.cjs'),E=require('./motif_engine.cjs'),B=require('./motif_panel.cjs'),
 P=require('./prior.cjs'),T=require('./temporal.cjs'),assert=require('node:assert/strict');
function fixed(tree){
  const lang=E.language(tree);
  const w=lang.map(e=>!e?.at&&!e?.local? .2 :
    typeof e.field==='string'&&['+ab','-ab'].includes(Array.isArray(e.local)?e.local.join(''):'')?.8/12:0);
  assert.equal(w.filter(v=>v>0).length,13);
  return [Array.from({length:6},(_,i)=>Math.tanh(.5*i)),w];
}
function control(h,r){
 const start=Date.now(),{p,key,cases}=H.family(h.id),s=S.source(h,key,p);
 assert.equal(h.id,r.id);assert.deepEqual(s.tree,r.prior);
 const specs=B.specs;
 const compiled={early:J.compile(s,'early')};
 // Insert a hand-specified mathematical prior only during compilation.
 try{
   B.specs=()=>({fixed:fixed(s.tree)});
   compiled.fixed=J.compile(s,'fixed');
 }finally{B.specs=specs}
 const ids=T.ar(16);
 const out=cases.map((w,i)=>{
   const ref=r.results[i],y=w.replies.slice(0,16);
   const scores={};
   for(const [name,q] of Object.entries(compiled)){
     assert.equal(q.paths,r.paths);
     const rank=q.rank(ids,y),j=rank.joint[0][0];
     assert.equal(rank.plain[0][0],ref.choice.ordinary);
     const same=Object.keys(ref.choice).find(a=>ref.choice[a]===j);
     const graph=same?null:J.exportGraph(s,q.trees[j],ids,y);
     const loss=[24,32].map(n=>{
        if(same)return ref.losses[n][same];
        const v=J.refit(graph,p,T.ar(n-8),w.replies.slice(0,n-8),w.query);
        return P.avg(v.map((z,l)=>(z-w.truth[l])**2));
     });
     scores[name]={j,same,loss};
   }
   return scores;
 });
 return {id:h.id,ms:Date.now()-start,out};
}
for(const file of process.argv.slice(2)){
 const raw=A.read(file.replace('joint_','jointbase_'));
 for(const [i,r] of A.read(file).entries())console.log(JSON.stringify(control(raw[i],r)));
}
