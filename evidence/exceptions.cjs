'use strict';
// Integrate each pair of uncertain sensor reliabilities jointly with graph,
// amplitude, slope, intercept and residual scale. The only approximation
// is the specified finite prior (at most two exceptional readings).
const E=require('./motif_engine.cjs'),P=require('./prior.cjs');
function state(z,y,base,collect,extra=99){
 const n=y.length,{a,b,d,err}=E.affine(z,y),u=P.avg(z),v=P.avg(y);
 const x=z.map(t=>t-u),r=y.map((t,i)=>t-a*z[i]-b);
 const h=i=>1+extra*(1-1/n-x[i]*x[i]/d);
 const exponent=-.5*(n+3);
 function emit(i,j,det,s,t,prior){
    const value=err-(i>=0?r[i]*s:0)-(j>=0?r[j]*t:0);
    if(value< -1e-7||!(det>0))throw Error('rank update');
    const slope=a-((i>=0?x[i]*s:0)+(j>=0?x[j]*t:0))/d;
    collect(i,j,base+Math.log(prior)-.5*Math.log(d*det)+exponent*Math.log(.016+Math.max(0,value)),slope,v-slope*u-(s+t)/n);
 }
 emit(-1,-1,1,0,0,.5);
 for(let i=0;i<n;i++){
    const m=h(i);
    emit(i,-1,m,extra*r[i]/m,0,.35/n);
    for(let j=0;j<i;j++){
       const l=h(j),c=-extra*(1/n+x[i]*x[j]/d),det=m*l-c*c;
       emit(i,j,det,extra*(l*r[i]-c*r[j])/det,extra*(m*r[j]-c*r[i])/det,.30/(n*(n-1)));
    }
 }
}
function refit(model,X,y,Q){
 const bins=[];let peak=-Infinity,work=0;
 for(const {j,edit,prior} of model.entries){
    const levels=j?E.levels:[0];
    for(const theta of levels){
       const call=x=>E.run(model.base,edit,theta,x);
       let mx=-Infinity,w=0,sl=0,ic=0,any=0;
       const prob=new Float64Array(y.length);
       state(X.map(call),y,Math.log(prior/levels.length),(i,k,score,a,b)=>{
         work++;
         if(score>mx){
           const f=Math.exp(mx-score);
           w*=f;sl*=f;ic*=f;any*=f;
           for(let h=0;h<prob.length;h++)prob[h]*=f;
           mx=score;
         }
         const m=Math.exp(score-mx);
         w+=m;sl+=m*a;ic+=m*b;
         if(i>=0){prob[i]+=m;any+=m}
         if(k>=0)prob[k]+=m;
       });
       bins.push({mx,w,sl,ic,any,call,prob});peak=Math.max(mx,peak);
    }
 }
 const z=Array(Q.length).fill(0),p=Array(y.length).fill(0);
 let total=0,any=0;
 for(const o of bins){
   const m=Math.exp(o.mx-peak);total+=m*o.w;any+=m*o.any;
   if(m*o.w<1e-14)continue;
   for(let i=0;i<Q.length;i++)z[i]+=m*(o.sl*o.call(Q[i])+o.ic);
   for(let i=0;i<p.length;i++)p[i]+=m*o.prob[i];
 }
 return {z:z.map(v=>v/total),p:p.map(v=>v/total),any:any/total,log:peak+Math.log(total),work};
}
module.exports={state,refit};
