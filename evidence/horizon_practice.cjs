'use strict';
// Match effort and memory. Fork every first purchase and always take
// the same deterministic second policy. Store the two potential training
// targets on the SAME trajectory so only the credit horizon changes.
const F=require('./value_practice.cjs'),A=require('./internal_panel.cjs'),
 V=require('./value.cjs'),G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),
 U=require('./value_trust.cjs'),{ar}=require('./temporal.cjs');
function pair(h){
 const start=Date.now(),{p,cases,models}=F.env(h),X=p.X.concat(p.offers);
 const options=V.choices(models,p,ar(8),p.y);
 const rows=options.map(({j,features})=>{
   const results=[cases[0],cases[2]].map(w=>{
     const y=p.y.concat(w.replies[j]),ix=ar(8).concat(8+j);
     const col=V.choices(models,p,ix,y);
     const second=V.pick(col,'impact').j;
     const two=ix.concat(second+8),y2=y.concat(w.replies[second]);
     function loss(g,b,r){
       const pred=G.fit(g,b.map(i=>X[i]),r,w.query);
       return P.avg(pred.map((v,i)=>(v-w.truth[i])**2));
     }
     const one=V.estimate(models,ix,y),next=V.estimate(models,two,y2);
     const q=U.decide(models,[j,second].map(i=>[i,0,0,0,0,w.replies[i]]),p);
     return [second,loss(one.graph,ix,y),loss(next.graph,two,y2),
       P.avg(U.fit(q.chosen,two.map(i=>X[i]),y2,w.query).map((v,i)=>(v-w.truth[i])**2))];
   });
   return {j,features:features.slice(0,16),results};
 });
 return {id:h.id,rows,ms:Date.now()-start};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(pair(h)));
module.exports={pair};
