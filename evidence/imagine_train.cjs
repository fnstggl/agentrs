'use strict';
// The training signal is prediction of remaining offers, never the query grade.
// Each prefix has the same evaluation set: twenty probes excluded from all fits.
const U=require('./imagine.cjs'),F=require('./transit_panel.cjs'),P=require('./prior.cjs'),
 T=require('./temporal.cjs'),D=require('./moment_trial.cjs'),R=require('./transit_read.cjs');
function learn(h){
 const {mix,summary}=U.remember(h.past.map(r=>r.tree)),env=F.environment(h.id,8),out={};
 for(const k of ['linked','independent']){
   const {p,w}=env[k],c=U.compiler(p,env.ops),r=c.solve(mix)(i=>w.replies[i]);
   const train=r.trace.map(a=>a[0]),hold=T.ar(24).filter(i=>!train.includes(i));
   const scores=r.trees.map((tree,j)=>{
     const fit=train.slice(0,j),x=p.X.concat(fit.map(i=>p.offers[i])),y=p.y.concat(fit.map(i=>w.replies[i]));
     const pred=D.deploy({tree,ops:env.ops},x,y,hold.map(i=>p.offers[i]));
     return P.avg(pred.map((v,i)=>(v-w.replies[hold[i]])**2));
   });
   out[k]={scores,trace:r.trace,states:r.states};
 }
 return {id:h.id,summary,out};
}
module.exports={learn};
if(require.main===module){
 const a=R.read();
 for(const j of process.argv.slice(2))console.log(JSON.stringify(learn(a[+j])));
}
