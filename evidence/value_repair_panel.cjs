'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),F=require('./value_practice.cjs'),G=require('./polarity_graph.cjs'),
 Q=require('./value_repair.cjs'),U=require('./value_reference.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function panel(h,r){
 const start=Date.now(),{p,cases,models}=F.env(h),X=p.X.concat(p.offers),out={id:h.id};
 for(const [t,w] of [['related',cases[0]],['foreign',cases[1]]]){
    const ans=out[t]={},Y=p.y.concat(w.replies);
    for(const k of ['live','impact']){
       const arm=r[t].out[k],trace=arm.ids.map(j=>[j,null,null,null,null,w.replies[j]]);
       const ids=ar(8).concat(arm.ids.map(i=>8+i)),q=U.decide(models,trace,p);
       function score(g){
         return [ids,ar(32)].map(ix=>P.avg(U.fit(g,ix.map(i=>X[i]),ix.map(i=>Y[i]),w.query).map((v,j)=>(v-w.truth[j])**2)));
       }
       const initial=score(q.chosen);
       assert.ok(initial.every((v,l)=>Math.abs(v-arm.loss[2][l])<1e-9));
       const {near,far,local,extra}=Q.rewire(h.base,h.rule,ids.map(i=>X[i]),ids.map(i=>Y[i]));
       const result={initial,local,extra};
       for(const [i,name] of ['plain','robust'].entries()){
         const better=far[i].v-Math.log(extra/local)>near[i].v;
         const margin=far[i].v-Math.log(extra/local)-Math.max(q.reference,near[i].v);
         const accept=margin>Math.log(8);
         result[name]={margin,accept,better,tree:far[i].g.tree,site:far[i].g.site,far:score(far[i].g),
           near:score(near[i].g),loss:accept?score(far[i].g):initial};
       }
       ans[k]=result;
    }
 }
 return {...out,ms:Date.now()-start};
}
for(const j of process.argv.slice(2)){
 const r=A.read('value_test_'+j+'.jsonl');
 for(const [i,h] of A.read('vs_exam_'+j+'.jsonl').entries())console.log(JSON.stringify(panel(h,r[i])));
}
