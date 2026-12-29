'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),P=require('./prior.cjs'),
 S=require('./span_panel.cjs'),K=require('./span_host.cjs'),Q=require('./judge_probe.cjs'),
 H=require('./judge_host.cjs'),V=require('./hinge_panel.cjs'),G=require('./retain.cjs'),
 T=require('./temporal.cjs'),W=require('./judge_weights.json'),J=require('./judge_panel.cjs'),
 assert=require('node:assert/strict');
const eq=assert.deepStrictEqual;
function check(h,r,key){
 eq(h.id,r.id);
 const source=S.source(h,key),o=r.data[key],host=key==='smooth'?K:B;
 let runs=0,full=0;
 const env=Object.fromEntries(J.kinds.map(k=>[k,host.experiment(h.id,k,S.seed).worlds[k==='stable'?k:r.site]]));
 for(const arm of J.arms){
    const a=o[arm],d=J.design(source,P.rng(80701+h.id*17),H.meter(h.id,key),arm);
    eq(a.choices,d.choices);eq(a.y,d.y);if(arm!=='plain')eq(a.proposal,d.proposal);
    const p=d.p;
    for(const name of ['original','full']){
       const eng=V.build({...source,p},name);
       for(const k of J.kinds){
          const w=env[k],y=d.y.concat(w.replies).slice(0,24);
          const {list,best,loss}=a.record[k][name];
          const state=eng.e.infer(T.ar(16),p.y.concat(y.slice(0,8)),eng.w);
          eq(G.roster(state.posterior,state.best),list);eq(state.best,best);
          if((h.id-4100)%12===0){
             const out=V.execute(eng,p,i=>y[i],T.ar(8));
             eq(out.stages.at(-1),{n:8,best,list});
             const v=V.grade(eng,p,{...w,replies:y},out);
             eq(loss,[v.loss.at(-1),v.cold]);full++;
          }
          runs++;
       }
    }
 }
 return {id:h.id,key,runs,full};
}
eq(require('./judge_train.cjs').train(A.read('judge_practice.jsonl')),W);
for(const f of process.argv.slice(2)){
 const rows=A.read(f),base=A.read(f.replace('judge_','querybase_'));
 for(const [i,h] of base.entries())for(const k of ['corner','smooth'])console.log(JSON.stringify(check(h,rows[i],k)));
}
