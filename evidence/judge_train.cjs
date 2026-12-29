'use strict';
const A=require('./internal_panel.cjs'),G=require('./hinge.cjs'),P=require('./prior.cjs'),
 Z=require('./probe_panel.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 J=require('./probe.cjs'),B=require('./motif_panel.cjs'),K=require('./span_host.cjs'),
 S=require('./span_panel.cjs'),Q=require('./judge_probe.cjs'),H=require('./judge_host.cjs');
function practice(h,v,key){
 if(h.id!==v.id)throw Error('history');
 G.install();
 const m=J.infer(h.past.map(t=>W.world(t.i).practice[0]));
 const smooth=J.run(m,'adapt',Z.world(h.id,false).meter(),[],5).models[4];
 const {p}=(key==='smooth'?K:B).experiment(h.id,'stable',S.seed);
 const {tree,models,record}=v.data[key];
 const proposal=Q.propose({tree,models,p,smooth},P.rng(80701+h.id*17));
 const buy=H.meter(h.id,key),y=proposal.asks.map(o=>buy(o.x));
 const features=Q.features(proposal,y);
 // Use old results only. The fixed arm heard the original offers.
 const advantage=P.avg(Object.values(record).map(z=>.5*(z.original.cold-z.fixed.cold+z.original.loss[4]-z.fixed.loss[4])));
 return {id:h.id,key,proposal,y,features,advantage};
}
function train(rows){
 return {blind:Q.fit(rows,'blind'),full:Q.fit(rows,'full')};
}
module.exports={practice,train};
if(require.main===module){
 if(process.argv[2]==='train')console.log(JSON.stringify(train(A.read('judge_practice.jsonl')),null,2));
 else for(const f of process.argv.slice(2)){
   const H=A.read(f),v=A.read(f.replace('spanbase_','span_'));
   for(let j=0;j<4;j++)for(const key of ['corner','smooth'])console.log(JSON.stringify(practice(H[j],v[j],key)));
 }
}
