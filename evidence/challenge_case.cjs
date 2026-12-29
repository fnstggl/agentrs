'use strict';
// Privileged simulator audit after the result, never used by the policies.
// Replace one estimated component at a time without changing the graph,
// selected operation or observations. Refit the output and amplitude.
const Z=require('./challenge_panel.cjs'),A=require('./internal_panel.cjs'),W=require('./tied.cjs'),
 D=require('./moment_trial.cjs'),P=require('./prior.cjs'),F=require('./transit_panel.cjs'),
 R=require('./reconsider_panel.cjs'),I=require('./internal.cjs');
function audit(h,rec){
 const {base}=R.source(h),id=h.id,{i}=F.indices(id)[8],law=W.world(i).law;
 const r=P.rng(477619+71*i),a=.48*r()-.65,b=.48*r()+.17,s=r()<.5?-1:1;
 const env=Z.trials(id,false),arm=rec.steady.record.active;
 const tree=arm.tree;
 if(JSON.stringify(tree)!==JSON.stringify(env.hidden))throw Error('tree');
 function exec(x,edit,theta,exact){
   function visit(t,pos){
     if(Number.isInteger(t))return x[t];
     const l=visit(t[1],pos+'L'),m=visit(t[2],pos+'R'),q=law[t[0]];
     let z=D.evalNode(base.ops[t[0]],l,m);
     if(exact.includes(t[0])){
       if(!q.split)z=D.evalNode(q,l,m);
       else{
         const [u,v,d]=q.split,k=v*l-u*m;
         const right=u*l+v*m>d+s*(.36*Math.abs(k-a)-.45*Math.abs(k-b)-.02);
         z=D.evalNode({left:right?q.right:q.left},l,m);
       }
     }
     if(!edit||edit.at!==pos)return z;
     const ctx={u:x[12],v:x[13],a:l,b:m,z,one:1};
     function term(f){
       if(typeof f==='string')return ctx[f];
       const c=term(f[1]),d=term(f[2]);return f[0]==='+'?c+d:f[0]==='-'?c-d:c*d;
     }
     return z+theta*term(edit.local)*term(edit.field);
   }
   return visit(tree,'');
 }
 const out={};
 for(const [name,case_] of Object.entries(arm.cases)){
   const {p,worlds}=env,w=worlds[name],edit=I.language(tree)[case_.edit];
   const X=p.X.concat(arm.trace.map(t=>t.x),case_.paid.map(j=>p.offers[j]));
   const y=p.y.concat(arm.trace.map(t=>t.reply),case_.paid.map(j=>w.replies[j]));
   const scores={};
   for(const [key,set] of Object.entries({original:[],smooth:[0],gate:[1],both:[0,1]})){
     let best=null;
     for(const theta of edit?I.levels:[0]){
       const f=I.affine(X.map(x=>exec(x,edit,theta,set)),y);
       if(!best||f.err<best.err)best={...f,theta};
     }
     const e=w.query.map((x,j)=>(best.b+best.a*exec(x,edit,best.theta,set)-w.truth[j])**2);
     scores[key]={mse:P.avg(e),worst:Math.max(...e),fit:best};
   }
   if(Math.abs(scores.original.mse-case_.loss[8])>1e-9)throw Error('readback');
   out[name]={edit,scores};
 }
 return out;
}
if(require.main===module)console.log(JSON.stringify(audit(A.read('history_23.jsonl')[3],A.read('challenge_23.jsonl')[3]),null,2));
