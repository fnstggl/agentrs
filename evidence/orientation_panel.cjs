'use strict';
const H=require('./horizon_host.cjs'),V=require('./value.cjs'),U=require('./value_trust.cjs'),
 G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),D=require('./orientation.cjs'),
 J=require('./polarity_host.cjs'),A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),
 assert=require('node:assert/strict');
function trial(h){
 const start=Date.now();require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id)),X=p.X.concat(p.offers);
 const models=G.compile({...h.base,p},h.rule),out={id:h.id};
 const all=ar(32);
 for(const [kind,w] of [['related',cases[0]],['foreign',cases[1]]]){
   const Y=p.y.concat(w.replies),at=ar(8),trace=[];
   const loss=pred=>P.avg(pred.map((v,j)=>(v-w.truth[j])**2));
   const fit=(g,a)=>D.cold(g,a.map(i=>X[i]),a.map(i=>Y[i]),w.query);
   const old=(g,a)=>loss(U.fit(g,a.map(i=>X[i]),a.map(i=>Y[i]),w.query));
   const record=out[kind]={};
   for(let t=1;t<=8;t++){
     const action=V.pick(V.choices(models,p,at,at.map(i=>Y[i])),'impact');
     const {j,mu,variance,predicted}=action;
     if(at.includes(j+8))throw Error('duplicate purchase');
     const forecast=[j,mu,variance,...predicted];
     const y=w.replies[j];
     trace.push([...forecast,y]);at.push(j+8);
     if(![2,4,8].includes(t))continue;
     const y0=at.map(i=>Y[i]),oldGate=U.decide(models,trace,p);
     const chosen=D.select(models,at,y0,X),g=chosen.artifact;
     const a=fit(g,at),b=fit(g,all);
     const row={ids:at.slice(8).map(i=>i-8),prob:a.prob,prob32:b.prob,site:g.site,
       hard:[loss(a.hard),loss(b.hard)],soft:[loss(a.soft),loss(b.soft)],half:[loss(a.half),loss(b.half)],
       original:[old(oldGate.chosen,at),old(oldGate.chosen,all)],ensemble:loss(D.average(models,chosen,w.query))};
     if(t===2&&a.prob>2/3+1e-10)throw Error('odds');
     if(t===8){
       const crossed=at.map(i=>i<8?Y[i]:cases[2].replies[i-8]);
       const other=D.select(models,at,crossed,X).artifact;
       const restored=D.select(models,at,y0,X).artifact;
       assert.deepEqual(restored,g);
       assert.deepEqual(fit(restored,at),a);
       assert.deepEqual(fit(restored,all),b);
       row.cross=[loss(fit(other,at).soft),loss(fit(other,all).soft)];
       row.artifact=g;
       row.trace=trace;
     }
     record[t]=row;
   }
   const restart=D.select(models,all,Y,X);
   record.restart=loss(fit(restart.artifact,all).soft);
   record.restartEnsemble=loss(D.average(models,restart,w.query));
 }
 if(out.related[2].ids[0]!==out.foreign[2].ids[0])throw Error('initial choice');
 return {...out,ms:Date.now()-start};
}
if(require.main===module)for(const name of process.argv.slice(2))for(const h of A.read(name))console.log(JSON.stringify(trial(h)));
module.exports={trial};
