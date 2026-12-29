'use strict';
// Learn recurring syntax and a scalar function on a node's latent inputs.
// No access to simulators, planted splices, site names or hidden activations.
const I=require('./internal.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),D=require('./moment_trial.cjs');
const {ar}=T;
const syntax=t=>typeof t==='string'?t:t.join('');
function signature(edit){
 if(!edit)return null;
 return [syntax(edit.field),syntax(edit.local)];
}
// Fit factorized empirical Bayes weights by reallocating responsibility
// over uncertain edits. Pool by syntax across nodes and devices.
function learn(rows){
 const s=rows[0].L.map(signature),keys=[0,1].map(j=>[...new Set(s.slice(1).map(x=>x[j]))]);
 let prior=ar(s.length,i=>i?.8/(s.length-1):.2);
 for(let t=0;t<12;t++){
   const c=keys.map(q=>Object.fromEntries(q.map(a=>[a,1/q.length])));
   let nil=1;
   for(const {likelihood:v} of rows){
     const p=prior.map((a,i)=>a*v[i]),sum=p.reduce((a,b)=>a+b,0);
     nil+=p[0]/sum;
     for(let i=1;i<s.length;i++)for(let j=0;j<2;j++)c[j][s[i][j]]+=p[i]/sum;
   }
   const alpha=nil/(rows.length+5);
   const raw=s.map(k=>k?c[0][k[0]]*c[1][k[1]]:0),d=raw.reduce((a,b)=>a+b,0);
   prior=raw.map((a,j)=>j?(1-alpha)*(.90*a/d+.1/(raw.length-1)):alpha);
 }
 return prior;
}
function observe(base,p,trace){
 const L=I.language(base.tree),ids=ar(8).concat(trace.map(v=>v[0]+8)),y=p.y.concat(trace.map(v=>v[4]));
 const all=p.X.concat(p.offers),X=ids.map(i=>all[i]);
 const uniform=L.map(()=>1/L.length);
 const likelihood=I.compile(base,p).infer(ids,y,uniform).posterior;
 return {base,L,X,y,likelihood};
}
function warp(z,q){
 if(!q)return z;
 const a=Math.abs(z),t=Math.min(q.length-1,Math.floor(a*2));
 const v=t===q.length-1?q[t]:q[t]+(2*a-t)*(q[t+1]-q[t]);
 return Math.sign(z)*v;
}
function encode(base,z,x){
 const path=[];
 function visit(t,k){
   if(typeof t==='number')return x[t];
   const a=visit(t[1],k+'L'),b=visit(t[2],k+'R'),y=D.evalNode(base.ops[t[0]],a,b);
   if(k===z.at){
      function evalTerm(expr){
        if(typeof expr==='string')return {a,b,z:y,one:1,u:x[12],v:x[13]}[expr];
        const l=evalTerm(expr[1]),r=evalTerm(expr[2]);
        return expr[0]==='+'?l+r:expr[0]==='-'?l-r:l*r;
      }
      path.push([y,evalTerm(z.field),evalTerm(z.local)]);
   }else if(z.at.startsWith(k)){
      const left=z.at[k.length]==='L';
      path.push([base.ops[t[0]],left,left?b:a]);
   }
   return y;
 }
 visit(base.tree,'');
 return path;
}
function apply(path,theta,q){
 const [y,u,v]=path[0];let x=y+theta*u*warp(v,q);
 for(let j=1;j<path.length;j++){
    const [p,left,a]=path[j];x=left?D.evalNode(p,x,a):D.evalNode(p,a,x);
 }
 return x;
}
// A likelihood for a proposed shared function. Each recipient refits its
// own parameters and the likelihood sums over latent locations and syntax.
function discover(rows,w){
 const tasks=rows.map(({base,X,y,L,likelihood})=>{
   const rank=ar(L.length-1,i=>i+1).sort((a,b)=>w[b]*likelihood[b]-w[a]*likelihood[a]).slice(0,8);
   const paths=rank.map(i=>X.map(x=>encode(base,L[i],x)));
   const score=z=>{const {d,err}=I.affine(z,y);return (.016+err)**(-.5*(y.length+3))/Math.sqrt(d)};
   const nil=w[0]*score(X.map(x=>I.run(base,null,0,x)));
   return q=>{
     let sum=nil;
     for(let j=0;j<paths.length;j++){
       let s=0;
       const p=paths[j].map(a=>[a[0][0],a[0][1]*warp(a[0][2],q),a]);
       for(const t of I.levels)s+=score(p.map(([y,r,a])=>{
         let v=y+r*t;
         for(let i=1;i<a.length;i++){
           const [op,left,b]=a[i];v=left?D.evalNode(op,v,b):D.evalNode(op,b,v);
         }
         return v;
       }));
       sum+=s*w[rank[j]]/I.levels.length;
     }
     return Math.log(sum);
   };
 });
 const score=q=>tasks.reduce((s,f)=>s+f(q),0)-q.slice(2).reduce((s,v,j)=>s+2*(v-2*q[j+1]+q[j])**2,0);
 let curve=[0,.5,1,1.5,2,2.5],best=score(curve);
 const log=[[curve,best]];
 for(const step of [.5,.25,.125,.0625]){
   for(const j of [5,4,3,2,1,2,3,4,5]){
     const current=curve;
     for(const l of [-2,-1,1,2]){
       const q=current.slice();q[j]+=step*l;
       const v=score(q);
       if(v>best){best=v;curve=q}
     }
   }
   log.push([curve,best]);
 }
 return {curve,log};
}
module.exports={learn,observe,encode,apply,discover,warp,signature};
