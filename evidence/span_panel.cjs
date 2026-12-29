'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),F=require('./transit_panel.cjs'),
 P=require('./prior.cjs'),W=require('./tied.cjs'),Z=require('./reconsider_panel.cjs'),
 T=require('./retain_panel.cjs'),G=require('./hinge.cjs'),R=require('./reconsider.cjs'),
 J=require('./probe.cjs'),C=require('./challenge.cjs'),L=require('./clean_exam.cjs'),O=require('./alternatives.cjs'),
 V=require('./hinge_panel.cjs'),S=require('./span_host.cjs'),U=require('./pursue.cjs'),D=require('./agreement.cjs');
const seed=199951003;
function source(h,key){
 G.install();
 const {base,old,memory}=Z.source(h),i=F.indices(h.id)[8].i;
 const s=key==='smooth'?S.build(h.id):null;
 const q=O.recover(s?s.channel:L.corner(i).channel(1));
 const original=s?(q.C?D.refine(q.model,q.rows,q.base):q.model):base.ops[1];
 const ops=[base.ops[0],original],m=J.infer(h.past.map(t=>W.world(t.i).practice[0]));
 const full=G.learn(original,q.rows,m).full;
 let past=old,trace=h.linked.arms.adapt5.trace;
 if(s){
   trace=U.compiler(s.p,ops).solve(memory)(s.read).trace;
   past={X:s.p.X.concat(trace.map(t=>s.p.offers[t[0]])),y:s.p.y.concat(trace.map(t=>t[3]))};
 }
 const env=key==='smooth'?S:B,{p}=env.experiment(h.id,'stable',seed);
 const prior=R.diffuse(R.prior(ops,past,memory));
 const tree=R.tree(C.winner(C.predict(ops,p,prior).robust));
 return {p,tree,models:{original,full},smooth:ops[0],count:q.rows.length,trace};
}
function trial(h){
 const start=Date.now(),data={};
 const site=P.rng(91341+h.id*511)()<.5?'middle':'deep';
 for(const key of ['corner','smooth']){
   const s=source(h,key),host=key==='smooth'?S:B,record={};
   for(const name of ['original','full']){
      const eng=V.build(s,name);
      for(const k of T.kinds){
         const env=host.experiment(h.id,k,seed),w=env.worlds[k==='stable'?k:site];
         if(JSON.stringify(env.p)!==JSON.stringify(s.p))throw Error('prefix');
         const r=record[k]??={};
         const run=forced=>V.grade(eng,s.p,w,V.execute(eng,s.p,i=>w.replies[i],forced));
         r[name]=run(null);
         if(name==='full')r.fixed=run(r.original.ids);
      }
   }
   data[key]={count:s.count,models:s.models,tree:s.tree,trace:s.trace,record};
 }
 return {id:h.id,site,data,ms:Date.now()-start};
}
module.exports={seed,source,trial};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
