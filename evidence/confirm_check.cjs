'use strict';
const H=require('./switch_host.cjs'),A=require('./internal_panel.cjs'),S=require('./switch_source.cjs'),
 P=require('./prior.cjs'),V=require('./hinge_panel.cjs'),C=require('./exceptions.cjs'),
 T=require('./temporal.cjs'),R=require('./rewire_check.cjs'),assert=require('node:assert/strict');
function verify(h,row,deep){
 assert.equal(h.id,row.id);
 const {p,key,cases}=H.family(h.id),s=deep?S.source(h,key,p):null;
 let checks=0;
 for(const [i,r] of row.results.entries()){
    const w=cases[i];
    assert.deepEqual(w.first,p.y);
    assert.deepEqual(w.tree,r.truth);
    assert.deepEqual(w.replies.slice(0,8),r.base);
    assert.deepEqual(w.replies.slice(8,16),r.y);
    for(const t of [24,32]){
       const z=r.losses[t];
       for(const [name,q] of Object.entries(r.weights))if(q!==.5)assert.equal(z[name],z[q?'best':'live']);
    }
    if(!deep)continue;
    const q=R.propose(s,r.base);
    assert.deepEqual(r.proposal,[q.chosen,q.first.best]);
    const predict=r.proposal.map(tree=>{
       const programs=['original','full'].map(name=>{
          const eng=V.build({...s,tree},name);
          const st=V.execute(eng,p,j=>r.base[j],T.ar(8)).stages.at(-1);
          return eng.pack(st.list);
       });
       return (n,x)=>{
          const a=programs.map(m=>C.refit(m,p.X.concat(p.offers.slice(0,n)),p.y.concat(w.replies.slice(0,n)),x).z);
          return a[0].map((v,j)=>(v+a[1][j])*.5);
       };
    });
    assert.deepEqual(predict.map(f=>f(8,p.offers.slice(0,8))),r.priorV);
    assert.deepEqual(predict.map(f=>f(8,p.offers.slice(8,16))),r.v);
    for(const t of [24,32]){
       const [a,b]=predict.map(f=>f(t-8,w.query));
       for(const [name,v] of Object.entries(r.weights)){
          const mse=P.avg(w.truth.map((y,k)=>(y-(a[k]*(1-v)+b[k]*v))**2));
          assert(Math.abs(mse-r.losses[t][name])<1e-12);
          checks++;
       }
    }
 }
 return {id:h.id,deep,checks};
}
for(const f of process.argv.slice(2)){
 const base=A.read(f.replace('confirm_','confirmbase_'));
 for(const [i,row] of A.read(f).entries())console.log(JSON.stringify(verify(base[i],row,(row.id-7100)%13===0)));
}
