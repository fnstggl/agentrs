'use strict';
// The previous 12 measurements and the new zero-control prefix have
// independent output gains. Integrate each readout separately.
const U=require('./transit.cjs'),S=require('./suspect.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
const {ar}=T,G=U.graph.length,N=G*81;
const lag=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));
const tree=j=>T.bind(U.graph[j%G],lag[Math.floor(j/G)]);
function support(ops,p,settled=0){
 const y=p.y,n=y.length,u=P.avg(y),v=y.reduce((s,z)=>s+(z-u)**2,0);
 const log=new Float64Array(N),scratch=new Float64Array(G*settled);
 let best=-Infinity;
 for(let h=0;h<81;h++){
   const x=p.X.map(row=>lag[h].map((l,j)=>row[4*l+j]));
   for(let g=0;g<G;g++){
     let a=0,b=0,c=0;
     for(let t=0;t<n;t++){
       const z=h&&t<settled?scratch[g*settled+t]:S.value(U.graph[g],ops,x[t]);
       if(!h&&t<settled)scratch[g*settled+t]=z;
       a+=z;b+=z*z;c+=z*(y[t]-u);
     }
     const d=.003+Math.max(0,b-a*a/n);
     const l=-.5*Math.log(d)-.5*(n+3)*Math.log(.016+Math.max(0,v-c*c/d));
     log[h*G+g]=l;best=Math.max(best,l);
   }
 }
 return log.map(x=>Math.exp(x-best));
}
function prior(ops,old,memory){
 const a=support(ops,old,8),w=a.map((x,j)=>x*memory.mass[j]);
 const s=w.reduce((s,x)=>s+x,0);
 return w.map(x=>x/s);
}
// Each sensor independently keeps its binding with probability .85 or
// moves to either other time. A small mass resets the graph entirely.
function diffuse(w){
 let x=w;
 for(let i=0;i<4;i++){
   const stride=G*3**i;
   x=x.map((a,j)=>{
     const k=j-Math.floor(j/stride)%3*stride;
     return .775*a+.075*(x[k]+x[k+stride]+x[k+2*stride]);
   });
 }
 return x.map(z=>.95*z+.05/N);
}
function choose(base,archive,p){
 const now=support(base.ops,p),soft=diffuse(archive);
 const topology=new Float64Array(G);
 for(let j=0;j<N;j++)topology[j%G]+=archive[j];
 const pick=w=>{let j=0,b=-1;for(let k=0;k<N;k++){const s=now[k]*w(k);if(s>b){j=k;b=s}}return tree(j)};
 return {keep:base.tree,restart:pick(()=>1),joint:pick(j=>archive[j]),
   shapes:pick(j=>topology[j%G]),flex:pick(j=>soft[j])};
}
module.exports={support,prior,diffuse,choose,tree};
