'use strict';
// An executable splice in the estimated tree. Inputs: a retained artifact,
// 8 spent observations, unlabelled experiments and a metered callback.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),D=require('./moment_trial.cjs');
const {ar}=T,M=require('./motif.cjs');
const binary=['+','-','*'];
function forms(x){
 const out=x.slice();
 for(const op of binary)for(let i=0;i<x.length;i++)for(let j=i+(op==='*'?0:1);j<x.length;j++)
   out.push([op,x[i],x[j]]);
 return out;
}
const conditions=forms(['u','v']),terms=['one',...forms(['a','b','z'])];
function expr(t,v){
 if(typeof t==='string')return v[t];
 const x=expr(t[1],v),y=expr(t[2],v);
 return t[0]==='+'?x+y:t[0]==='-'?x-y:x*y;
}
function addresses(t,k=''){
 return typeof t==='number'?[]:[k,...addresses(t[1],k+'L'),...addresses(t[2],k+'R')];
}
function language(tree){
 const out=[null];
 for(const at of addresses(tree))for(const field of conditions)for(const local of terms)out.push({at,field,local});
 return out;
}
function run(base,edit,theta,x,readout=false){
 let extra=0;
 function node(t,k){
   if(typeof t==='number')return x[t];
   const a=node(t[1],k+'L'),b=node(t[2],k+'R'),z=D.evalNode(base.ops[t[0]],a,b);
   if(edit&&edit.at===k){
     const ctx={a,b,z,one:1,u:x[12],v:x[13]};
     const d=theta*expr(edit.field,ctx)*M.warp(expr(edit.local,ctx),edit.curve);
     if(readout)extra=d;else return z+d;
   }
   return z;
 }
 return node(base.tree,'')+extra;
}
const levels=[-.9,-.65,-.45,-.3,-.15,.15,.3,.45,.65,.9];
function affine(z,y){
 const u=P.avg(y),v=P.avg(z);
 let c=0,d=.003;
 for(let i=0;i<y.length;i++){c+=(z[i]-v)*(y[i]-u);d+=(z[i]-v)**2}
 const a=c/d,b=u-a*v;
 let err=.003*a*a;
 for(let i=0;i<y.length;i++)err+=(y[i]-a*z[i]-b)**2;
 return {a,b,err,d};
}
// Cold fit. The deployed artifact carries only the splice syntax, never a
// fitted coefficient or readout from the investigation.
function fresh(base,edit,readout,X,Y,Q){
 const q=JSON.parse(JSON.stringify({base,edit}));
 let top;
 for(const theta of edit?levels:[0]){
   const f=affine(X.map(x=>run(q.base,q.edit,theta,x,readout)),Y);
   if(!top||f.err<top.err)top={...f,theta};
 }
 return Q.map(x=>top.b+top.a*run(q.base,q.edit,top.theta,x,readout));
}
function compile(base,p,curve=null){
 const readout=false;
 const L=language(base.tree),X=p.X.concat(p.offers),K=L.length;
 const table=[],index=[],theta=[];
 for(const edit of L)if(edit)edit.curve=curve;
 for(let i=0;i<K;i++)for(const t of i?levels:[0]){
   table.push(Float64Array.from(X,x=>run(base,L[i],t,x,readout)));index.push(i);theta.push(t);
 }
 function infer(ids,y,weights){
   const u=P.avg(y),n=y.length;
   let ss=0;for(let i=0;i<n;i++)ss+=(y[i]-u)**2;
   const raw=new Float64Array(table.length),a=raw.slice(),b=raw.slice();
   let max=-Infinity;
   for(let j=0;j<table.length;j++){
     const col=table[j];let s=0,q=0,c=0;
     for(let t=0;t<n;t++){const x=col[ids[t]];s+=x;q+=x*x;c+=x*(y[t]-u)}
     const d=.003+Math.max(0,q-s*s/n);a[j]=c/d;b[j]=u-a[j]*s/n;
     const e=Math.max(0,ss-c*c/d);
     const prior=weights?weights[index[j]]:index[j]?.8/(K-1):.2;
     raw[j]=Math.log(prior/(index[j]?levels.length:1))-.5*Math.log(d)-.5*(n+3)*Math.log(.016+e);
     max=Math.max(max,raw[j]);
   }
   let total=0;const post=new Float64Array(K);
   for(let j=0;j<raw.length;j++){total+=raw[j]=Math.exp(raw[j]-max);post[index[j]]+=raw[j]}
   const best=post.indexOf(Math.max(...post));
   let j=0,h=0;const draws=ar(64,t=>{
     while(j+1<raw.length&&h+raw[j]<(t+.5)*total/64)h+=raw[j++];
     return j;
   });
   const forecast=i=>draws.map(j=>a[j]*table[j][8+i]+b[j]);
   return {peak:post[best]/total,forecast,best,posterior:Array.from(post,v=>v/total),
      explain:i=>draws.filter((j,k)=>draws.indexOf(j)===k).sort((a,b)=>raw[b]-raw[a]).slice(0,2)
        .map(j=>[index[j],theta[j],a[j]*table[j][8+i]+b[j]])};
 }
 function solve(buy,forced=null,weights=null,policy='info',limit=8){
   const ids=ar(8),y=p.y.slice(),free=ar(24),trace=[],edits=[],peaks=[];
   for(let t=0;t<=limit;t++){
     const state=infer(ids,y,weights);edits.push(state.best);peaks.push(state.peak);
     if(t===limit)return {trace,edits,peaks};
     const choices=T.rank(state,free);
     const c=forced?choices.find(a=>a.id===forced[t]):T.pick(choices,policy);
     if(!c)throw Error('purchase');
     const forecast=[c.id,c.mu,c.variance,state.explain(c.id)];
     const observed=buy(c.id);
     trace.push([...forecast,observed]);ids.push(8+c.id);y.push(observed);free.splice(free.indexOf(c.id),1);
   }
 }
 return {solve,L,infer,count:table.length};
}
module.exports={compile,language,run,fresh,addresses,levels,affine};
