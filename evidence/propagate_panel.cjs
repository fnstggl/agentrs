'use strict';
const T=require('./temporal.cjs'),P=require('./prior.cjs'),D=require('./moment_trial.cjs'),
 W=require('./tied.cjs'),H=require('./clean_exam.cjs'),F=require('./transit_panel.cjs'),
 U=require('./pursue.cjs'),A=require('./alternatives.cjs'),B=require('./agreement.cjs'),
 J=require('./probe.cjs'),R=require('./revision.cjs');
const {ar}=T;
const {world,switchPart}=require('./probe_panel.cjs'),V=require('./propagate.cjs');
function trial(id){
 const t0=Date.now(),past=F.pastPrograms(id),middle=Date.now(),mem=U.remember(past.map(q=>q.tree)).mix;
 const history=past.map(v=>W.world(v.i).practice[0]),m=J.infer(history);
 const i=F.indices(id)[8].i,q=switchPart(i),start=Date.now();
 function test(shift){
   const host=world(id,shift),{p,w}=host,arms={},runs={},times={};

   const short=J.run(m,'adapt',host.meter(),[],5),draw=V.proposals(m,short.trace),rot=V.proposals(m,short.trace,true);
   function deploy(name,model,params=null,fixed=null){
     const ops=[model,q],used=new Set(),t=Date.now(),c=V.compiler(p,ops);
     const v=c.solve(mem,params,fixed)(j=>{
       if(used.size>=4||used.has(j)||!Number.isInteger(j)||j<0||j>=24)throw Error('offer');
       used.add(j);return w.replies[j];
     });
     F.grade(v,p,w,ops);
     arms[name]={trace:v.trace,trees:v.trees,loss:v.loss,refits:v.refits,ms:Date.now()-t};
   }
   const model=short.models.at(-1);
   deploy('point',model);
   deploy('soft',model,'soft');
   deploy('turn',model,rot);
   deploy('joint',model,draw);
   deploy('fixed',model,draw,arms.point.trace.map(t=>t[0]));
   deploy('eight',J.run(m,'adapt',host.meter()).models.at(-1));
   deploy('scale',J.run(m,'scale',host.meter()).models.at(-1));
   deploy('full',R.surface(host.reference()).p);
   return {arms,probes:short.trace.map(t=>[t.id,t.mean,t.y,t.free])};
 }
 const linked=test(false),shifted=test(true);
 return {id,past,sign:m.signed,linked,shifted,times:[middle-t0,start-middle,Date.now()-start]};
}
module.exports={world,switchPart,trial};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(trial(+id)));
