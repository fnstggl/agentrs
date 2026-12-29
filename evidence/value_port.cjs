'use strict';
// Compare with previous independently coded posterior calculations.
// Replay the public IDs. Erase the proposals and use only their receipts.
// Re-evaluate known-structure and ordinary losses for the first two tests.
const A=require('./internal_panel.cjs'),G=require('./polarity_graph.cjs'),V=require('./value.cjs'),
 F=require('./value_practice.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),
 T=require('./polarity_trust.cjs'),assert=require('node:assert/strict');
function check(h,r){
 const {p,cases:[w],models}=F.env(h),X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
 const out={id:h.id};
 for(const k of ['live','impact']){
   const z=r.related.out[k],order=z.ids;
   const rep=G.investigate(models,p,j=>w.replies[j],order),a=z.loss[2];
   const q=T.decide(models,rep.trace,p),score=ix=>P.avg(T.fit(q.chosen,ix.map(j=>X[j]),ix.map(j=>Y[j]),w.query).map((v,j)=>(v-w.truth[j])**2));
   let err=Math.max(Math.abs(score(rep.at)-a[0]),Math.abs(score(ar(32))-a[1]));
   let delta=0;
   if(k==='live')for(const [i,t] of rep.trace.entries()){
     const v=r.related.trace[i];
     assert.equal(t[0],v[0]);assert.ok(Math.abs(t[5]-v[5])<1e-10);
     for(const j of [1,2])delta=Math.max(delta,Math.abs(t[j]-v[j]));
   }
   assert.ok(err<1e-10&&delta<1e-9);
   const inside=rep.at.slice(8,10),sel=rep.at.slice(0,10),ix=sel.map(i=>X[i]),yy=sel.map(i=>Y[i]);
   const amp=P.avg(inside.map(j=>Math.abs(X[j][12])));
   const known={tree:w.tree,site:w.site,ops:[h.base.smooth,h.base.models.full],rule:h.rule};
   const loss=P.avg(G.fit(known,ix,yy,w.query).map((v,j)=>(v-w.truth[j])**2));
   out[k]={err,delta,amp,loss};
 }
 return out;
}
for(const j of process.argv.slice(2)){
 const r=A.read('value_test_'+j+'.jsonl');
 for(const [i,h] of A.read('vs_exam_'+j+'.jsonl').entries())console.log(JSON.stringify(check(h,r[i])));
}
