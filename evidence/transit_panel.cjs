'use strict';
const T=require('./temporal.cjs'),P=require('./prior.cjs'),E=require('./clean_exam.cjs'),
 H=require('./curve_host.cjs'),L=require('./reliable.cjs'),D=require('./moment_trial.cjs'),
 W=require('./tied.cjs'),B=require('./paths.cjs'),M=require('./transit.cjs');
const {ar}=T;
function shuffle(r){
 const a=ar(4);
 for(let i=3;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
 return a;
}
// Hidden environment only. Propagate clock values along a wiring diagram.
// Half the histories lose information at some branches.
function clock(id){
 const r=P.rng(971003+301*id),init=Math.floor(3*r()),action=shuffle(r);
 const offset=ar(4,()=>Math.floor(3*r())),flip=ar(4,()=>r()<.5);
 flip[action[0]]=true;
 function step(t,edge){
   if(id%2){
     if(edge===action[0])return Math.min(2,t+1);
     if(edge===action[1])return Math.max(0,t-1);
     if(edge===action[2])return (t+1)%3;
   }
   return (3+offset[edge]+(flip[edge]?-t:t))%3;
 }
 return tree=>{
   const times=[];
   function visit(q,t){
     if(typeof q==='number'){times[q]=t;return}
     visit(q[1],step(t,q[0]*2));visit(q[2],step(t,q[0]*2+1));
   }
   visit(tree,init);
   return times;
 };
}
function held(i){
 const r=P.rng(791937+97*i),[a,b,c,d]=shuffle(r),op=()=>+(r()<.5);
 return r()<.5?[op(),a,[op(),[op(),b,c],d]]:[op(),[op(),a,[op(),b,c]],d];
}
const old=P.language([],4).graph;
function indices(id){
 const out=[],seen=new Set(),base=500000+id*40;
 for(let i=base;out.length<8;i++){
   if(i>=base+30)throw Error('collision');
   const j=Math.floor(P.rng(9600+39*i)()*old.length);
   if(!seen.has(j)){seen.add(j);out.push({i,g:old[j]})}
 }
 const i=base+39,g=held(i);
 if(old.some(t=>JSON.stringify(t)===JSON.stringify(g)))throw Error('seen recipient');
 return out.concat({i,g});
}
function recipient(i,g){
 const {law}=W.world(i),r=P.rng(477619+71*i);
 const a=-.65+.48*r(),b=.17+.48*r(),dir=r()<.5?-1:1;
 function evaluate(t,x){
   if(typeof t==='number')return x[t];
   const l=evaluate(t[1],x),m=evaluate(t[2],x),q=law[t[0]];
   if(!q.split)return D.evalNode(q,l,m);
   const [u,v,h]=q.split,z=v*l-u*m;
   return D.evalNode({...q,split:[u,v,h+dir*(.36*Math.abs(z-a)-.45*Math.abs(z-b)-.02)]},l,m);
 }
 return E.direct(i,(_,x)=>evaluate(g,x));
}
function environment(id,k){
 const {i,g}=indices(id)[k],host=k===8?E.corner(i):H.teacher(i,'arc');
 const h=k===8?recipient(i,g):host.scenario(),ops=L.parts(host).repair;
 const original=h.twins[0],lag=clock(id)(g);
 const move=x=>x.map((_,j)=>x[j%4+4*((Math.floor(j/4)+3+original.lag[j%4]-lag[j%4])%3)]);
 const p={X:h.public.X,y:h.public.y,offers:h.public.offers.map(move)},query=original.query.map(move);
 for(const x of h.public.X.concat(h.public.offers,original.query)){
   const v=move(x);
   for(let j=0;j<4;j++)if(x[original.lag[j]*4+j]!==v[lag[j]*4+j])throw Error('rotation');
 }
 return {i,ops,linked:{p,w:{...original,query,lag}},independent:{p:h.public,w:original}};
}
function pastPrograms(id){
 const past=[],empty=B.memory([],'empty');
 for(let k=0;k<8;k++){
   const {i,ops,linked:{p,w}}=environment(id,k),compile=B.compiler(p,ops);
   const a=compile.solve(empty)(j=>w.replies[j]);
   past.push({i,tree:a.trees[4],trace:a.trace});
 }
 return past;
}
function grade(v,p,w,ops){
 const ids=ar(8).concat(v.trace.map(t=>8+t[0])),X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
 function score(tree,idx){
   const pred=D.deploy({ops,tree},idx.map(i=>X[i]),idx.map(i=>Y[i]),w.query);
   return P.avg(pred.map((z,j)=>(z-w.truth[j])**2));
 }
 v.loss=v.trees.map((t,j)=>score(t,ids.slice(0,8+j)));
 v.refits=v.trees.map(t=>score(t,ar(32)));
}
function trial(id){
 const start=Date.now(),past=pastPrograms(id),begin=Date.now(),{mem,searches}=M.memories(past.map(v=>v.tree)),ready=Date.now();
 const held=environment(id,8),{ops}=held;
 function test({p,w}){
   const c=M.compiler(p,ops),out={};
   const run=(q,forced)=>c.solve(q,4,forced)(j=>w.replies[j]);
   for(const [k,q] of Object.entries(mem))out[k]=run(q);
   out.fixed=run(mem.all,out.empty.trace.map(t=>t[0]));
   for(const v of Object.values(out))grade(v,p,w,ops);
   return {out,unique:c.count()};
 }
 const linked=test(held.linked),independent=test(held.independent);
 return {id,past,target:held.i,searches,linked,independent,times:[begin-start,ready-begin,Date.now()-ready]};
}
module.exports={trial,environment,indices,clock,pastPrograms,grade};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(trial(+id)));
