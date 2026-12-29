'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),F=require('./transit_panel.cjs'),
 P=require('./prior.cjs'),W=require('./tied.cjs'),Z=require('./reconsider_panel.cjs'),
 T=require('./retain_panel.cjs'),G=require('./hinge.cjs'),R=require('./reconsider.cjs'),
 J=require('./probe.cjs'),C=require('./challenge.cjs'),L=require('./clean_exam.cjs'),O=require('./alternatives.cjs'),
 V=require('./hinge_panel.cjs'),S=require('./span_host.cjs'),U=require('./pursue.cjs'),D=require('./agreement.cjs');
const seed=199951003;
function source(h,key,p){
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
 const prior=R.diffuse(R.prior(ops,past,memory));
 const tree=R.tree(C.winner(C.predict(ops,p,prior).robust));
 return {p,tree,models:{original,full},smooth:ops[0],count:q.rows.length,trace};
}
module.exports={source};
