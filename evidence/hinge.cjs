'use strict';
// Reconstruct a switching operation using the same purchased responses.
// A candidate is a polygonal line in the local coordinate system. Its
// straight end segments extend beyond the calibration square.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),J=require('./probe.cjs'),
 D=require('./moment_trial.cjs');
const {ar}=T;
const ordinary=D.evalNode;
function height(z,v){
 let h=v[0]+z*v[1];
 for(let i=2;i<v.length;i+=2)h+=v[i]*Math.max(0,z-v[i+1]);
 return h;
}
function evalNode(p,x,y){
 if(!p.segments)return ordinary(p,x,y);
 const [u,v,h]=p.split;
 const q=u*x+v*y-h>height(v*x-u*y,p.segments)?p.right:p.left;
 return ordinary({left:q},x,y);
}
// Install only in this study's own synchronous process. All callers,
// including the counterfactual and cold deployment, see the same operator.
function install(){D.evalNode=evalNode}
function solve(A){
 for(let i=0;i<A.length;i++){
   const v=A[i][i];
   for(let j=i;j<=A.length;j++)A[i][j]/=v;
   for(let k=0;k<A.length;k++)if(k!==i){
     const d=A[k][i];for(let j=i;j<=A.length;j++)A[k][j]-=d*A[i][j];
   }
 }
 return A.map(r=>r.at(-1));
}
// Residuals yield noisy evidence about which conditional function ran.
// Clipping caps the influence of misfitted outputs.
function signs(q,rows){
 const [u,v,h]=q.split;
 return rows.map(([a,b,y])=>{
   const r=q.right,l=q.left;
   const cost=c=>(ordinary({left:c},a,b)-y)**2;
   const x=cost(l),z=cost(r);
   const diff=(x-z)/.0032;
   return {d:u*a+v*b-h,t:v*a-u*b,w:Math.min(1,Math.abs(diff)/3,.01/(.0001+Math.min(x,z))),y:diff>0?1:-1};
 });
}
// Minimize regularized negative log likelihood with a stable damped
// Newton step. The knot count and positions are searched separately.
function estimate(data,knots,start){
 const p=2+knots.length,pen=[8,4,...knots.map(()=>2)],f=data.map(o=>[1,o.t,...knots.map(k=>Math.max(0,o.t-k))]);
 let beta=start?start.slice():ar(p,()=>0);
 function obj(w,sd,A){
   let s=0;
   for(let i=0;i<p;i++){s+=.5*pen[i]*w[i]**2;if(A){A[i][p]=pen[i]*w[i];A[i][i]=pen[i]}}
   for(let i=0;i<data.length;i++){
     const {y,d,w:wt}=data[i],x=f[i];
     let r=-d;for(let j=0;j<p;j++)r+=w[j]*x[j];r*=y/sd;
     s+=wt*(Math.max(0,r)+Math.log1p(Math.exp(-Math.abs(r))));
     if(A){
       const a=1/(1+Math.exp(-r)),c=wt*a*(1-a)/(sd*sd);
       for(let j=0;j<p;j++){
         A[j][p]+=wt*y*a*x[j]/sd;
         for(let k=0;k<p;k++)A[j][k]+=c*x[j]*x[k];
       }
     }
   }
   return s;
 }
 for(const sd of (start?[.004]:[.06,.015,.004]))for(let n=0;n<10;n++){
   const A=ar(p,()=>ar(p+1,()=>0)),base=obj(beta,sd,A),g=solve(A);
   let next=beta,loss=base;
   for(let z=1;z>=1/2048;z/=2){
     const b=beta.map((x,j)=>x-z*g[j]),v=obj(b,sd);
     if(v<loss){loss=v;next=b;break}
   }
   beta=next;
   if(base-loss<1e-5)break;
 }
 return {value:obj(beta,.004)+1.6*knots.length,knots,beta,
   segments:beta.slice(0,2).concat(knots.flatMap((x,i)=>[beta[2+i],x]))};
}
function search(data,max=4){
 let win=estimate(data,[]),band=[win];
 const grid=ar(21,i=>(i-10)/10);
 for(let depth=1;depth<=max;depth++){
   const seen=new Set(),pool=[];
   for(const a of band)for(const v of grid){
     if(a.knots.some(z=>Math.abs(z-v)<.09))continue;
     const knots=[...a.knots,v].sort((a,b)=>a-b),id=knots.join(',');
     if(seen.has(id))continue;
     seen.add(id);
     const b=a.beta.slice();b.splice(2+knots.indexOf(v),0,0);
     pool.push(estimate(data,knots,b));
   }
   band=pool.sort((a,b)=>a.value-b.value).slice(0,3);
   if(band[0].value<win.value)win=band[0];
 }
 for(const step of [.05,.025,.0125])for(let j=0;j<win.knots.length;j++){
   const start=win;
   for(const sign of [-1,1]){
     const k=start.knots.slice();k[j]+=sign*step;
     if((j&&k[j]<=k[j-1])||k[j]>=k[j+1])continue;
     const alt=estimate(data,k,start.beta);
     if(alt.value<win.value)win=alt;
   }
 }
 return win;
}
// Reuse magnitude and sparsity estimates learned from earlier smooth
// components as a defeasible prior on both leaves.
function leaves(q,rows,memory){
 const s=[J.prior(memory,'adapt'),J.prior(memory,'adapt')];
 for(const [x,y,z] of rows){
   const l=ordinary({left:q.left},x,y),r=ordinary({left:q.right},x,y);
   const d=evalNode(q,x,y),a=Math.abs(z-l),b=Math.abs(z-r);
   const i=Math.abs(a-b)>.08?+(a>b):+(d===r);
   if((i?b:a)<.20)s[i]=J.posterior(s[i],J.features(x,y),z);
 }
 const w=s.map(J.center);
 return {...q,left:w[0],right:w[1]};
}
function learn(q,rows,memory){
 if(!q.split)return {segments:q,leaves:q,full:q};
 const change=p=>({...p,m:null,segments:search(signs(p,rows)).segments});
 const a=change(q),b=leaves(q,rows,memory);
 let c=change(b);
 c=leaves(c,rows,memory);
 return {segments:a,leaves:b,full:c};
}
module.exports={install,height,evalNode,signs,search,leaves,learn};
