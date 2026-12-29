'use strict';
// Posthoc bottleneck interventions. No oracle fields used by a live buyer.
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),G=require('./polarity_graph.cjs'),
 U=require('./value_trust.cjs'),E=require('./motif_engine.cjs'),F=require('./value_practice.cjs'),
 {ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function examine(h,r){
 assert.equal(r.id,h.id);
 const {cases:[w],p,models}=F.env(h),X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
 const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const available=models.some(m=>same(m.graph.tree,w.tree));
 const out={id:h.id,available};
 for(const k of ['live','impact']){
    const z=r.related.out[k],trace=z.ids.map(j=>[j,null,null,null,null,w.replies[j]]);
    out[k]=[2,4,8].map((n,i)=>{
       const at=ar(8).concat(z.ids.slice(0,n).map(j=>8+j)),x=at.map(j=>X[j]),y=at.map(j=>Y[j]);
       const q=U.decide(models,trace.slice(0,n),p),g=q.chosen;
       const loss=a=>P.avg(a.map((v,j)=>(v-w.truth[j])**2));
       const score=t=>loss(U.fit(t,x,y,w.query));
       assert.ok(Math.abs(score(g)-z.loss[i][0])<1e-10);
       const o={tree:w.tree,site:w.site,ops:[h.base.smooth,h.base.models.full],rule:h.rule};
       const fine=ar(181,j=>(j-90)/100).map(t=>({t,...E.affine(x.map(v=>G.run(o,v,t)),y)})).sort((a,b)=>a.err-b.err)[0];
       return {tree:same(g.tree,w.tree),site:g.site===w.site,transfer:q.odds>0,
         live:score(g),force:score({...g,rule:h.rule,independent:false}),
         oracle:score(o),old:score({...o,ops:[h.base.smooth,h.base.models.original]}),
         fine:loss(w.query.map(v=>fine.b+fine.a*G.run(o,v,fine.t)))};
    });
 }
 return out;
}
for(const j of process.argv.slice(2)){
 const r=A.read('value_test_'+j+'.jsonl');
 for(const [i,h] of A.read('vs_exam_'+j+'.jsonl').entries())console.log(JSON.stringify(examine(h,r[i])));
}
