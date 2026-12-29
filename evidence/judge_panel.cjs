'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),P=require('./prior.cjs'),
 S=require('./span_panel.cjs'),K=require('./span_host.cjs'),Q=require('./judge_probe.cjs'),
 H=require('./judge_host.cjs'),V=require('./hinge_panel.cjs'),G=require('./retain.cjs'),
 T=require('./temporal.cjs'),W=require('./judge_weights.json');
const kinds=['familiar','changed','misleading','stable'],arms=['active','random','plain'];
function design(s,random,buy,arm){
 const proposal=Q.propose(s,random,arm==='random');
 const asks=arm==='plain'?[]:proposal.asks;
 const y=asks.map(a=>buy(a.x));
 const blind=Q.decide({blind:proposal.base},W,'blind');
 const choices={blind};
 if(arm!=='plain'){
   const reflect=y.map((v,i)=>asks[i].old+asks[i].revised-v);
   const features=Q.features(proposal,y);
   choices.agent=Q.decide(features,W,'full');
   choices.direct=features.direct>=0?'full':'original';
   choices.cross=Q.decide(Q.features(proposal,reflect),W,'full');
   choices.back=Q.decide(Q.features(proposal,y.slice()),W,'full');
   if(choices.agent!==choices.back)throw Error('restore');
 }
 const p={...s.p,offers:asks.map(q=>q.x).concat(s.p.offers.slice(0,24-y.length))};
 return {p,proposal,y,choices};
}
// Fit coefficients only after the graph set has been serialized.
function predict(eng,p,stage,labels,query){
 const model=eng.pack(stage.list);
 const fitted=G.fit(model,p.X.concat(p.offers.slice(0,labels.length)),p.y.concat(labels));
 return Array.from(G.predictions(model,fitted,query,stage.best).joint);
}
function deploy(eng,p,read,query){
 const first=T.ar(8,read);
 const state=eng.e.infer(T.ar(16),p.y.concat(first),eng.w);
 const stage={best:state.best,list:G.roster(state.posterior,state.best)};
 const early=predict(eng,p,stage,first,query);
 const all=first.concat(T.ar(16,i=>read(8+i)));
 return {stage,outputs:[early,predict(eng,p,stage,all,query)]};
}
function trial(h){
 const start=Date.now(),data={};
 const site=P.rng(91341+h.id*511)()<.5?'middle':'deep';
 for(const key of ['corner','smooth']){
   const s=S.source(h,key),host=key==='smooth'?K:B;
   const cases=Object.fromEntries(kinds.map(k=>[k,host.experiment(h.id,k,S.seed).worlds[k==='stable'?k:site]]));
   const block=data[key]={};
   for(const arm of arms){
     const {p,proposal,y,choices}=design(s,P.rng(80701+h.id*17),H.meter(h.id,key),arm);
     const record={},selected=choices.agent||choices.blind;
     const store=block[arm]={proposal:arm==='plain'?null:proposal,y,choices,record};
     const outputs={},time=Date.now();
     for(const name of [selected,selected==='full'?'original':'full']){
       const eng=V.build({...s,p},name);
       for(const [kind,w] of Object.entries(cases)){
         if(JSON.stringify(w.first)!==JSON.stringify(p.y))throw Error('prefix differs');
         let next=0;
         const d=deploy(eng,p,i=>{
            if(i!==next++||i>=24)throw Error('budget');
            return i<y.length?y[i]:w.replies[i-y.length];
         },w.query);
         const err=z=>P.avg(z.map((v,i)=>(v-w.truth[i])**2));
         const r=record[kind]??={};
         r[name]={...d.stage,loss:d.outputs.map(err)};
         if(name===selected)outputs[kind]=d.outputs;
         else r.mix=d.outputs.map((v,t)=>err(v.map((a,j)=>(a+outputs[kind][t][j])/2)));
       }
       store[name+'Ms']=Date.now()-(name===selected?time:time+store[selected+'Ms']);
     }
   }
 }
 return {id:h.id,site,data,ms:Date.now()-start};
}
module.exports={kinds,arms,design,predict,deploy,trial};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
