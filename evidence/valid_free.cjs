'use strict';
// One circuit with a latent source identity. Jointly marginalize the
// orientation of its effect, magnitude, offset and scale on that circuit.
// The only switch prior is the rule learned upstream. No host imports.
const G=require('./polarity_graph.cjs'),E=require('./motif_engine.cjs'),P=require('./prior.cjs');
const bell=[[-Math.sqrt(3),1/6],[0,2/3],[Math.sqrt(3),1/6]];
const sum=v=>v.reduce((s,x)=>s+x,0);
const add=(a,b)=>Math.max(a,b)+Math.log1p(Math.exp(-Math.abs(a-b)));
const dot=(q,x)=>q.reduce((s,v,i)=>s+v*x[i],0);
const levels=g=>g.site?E.levels:[0];
function refit(graph,X,Y,cols){
 const n=X.length;
 if(n<8||Y.length!==n)throw Error('missing observations');
 const ts=levels(graph),d=ts.length;
 const Z=cols||ts.map(t=>X.map(x=>G.run(graph,x,t)));
 const steady=Z[0].slice(0,8),avg=P.avg(steady),f=E.affine(steady,Y.slice(0,8));
 const band=Math.sqrt((.016+f.err)/11);
 const z=[],score=[];
 // Same likelihood for the first 8 readings under either source.
 const logCal=-.5*Math.log(f.d)-5.5*Math.log(.016+f.err);
 for(const [u,wu] of bell)for(const [v,wv] of bell){
   const a=f.a+u*band/Math.sqrt(f.d),b=f.b-(a-f.a)*avg+v*band/Math.sqrt(8);
   const start=Math.log(wu*wv/d);
   const ll=(j,y)=>-2.5*Math.log1p(((y-a*j-b)/band)**2/4);
   for(let k=0;k<d;k++){
     let tied=start,free=start;
     for(let i=8;i<n;i++){
       const r=ll(Z[k][i],Y[i]),s=ll(Z[d-1-k][i],Y[i]);
       tied+=r;free+=add(r,s)-Math.LN2;
     }
     z.push({a,b,k});score.push(tied,free);
   }
 }
 const peak=Math.max(...score),w=score.map(q=>Math.exp(q-peak));
 const A=[0,1].map(t=>{
   const total=sum(z.map((_,i)=>w[2*i+t]));
   const slopes=ts.map(()=>0);let intercept=0;
   for(let i=0;i<z.length;i++){
     const {a,b,k}=z[i],p=w[2*i+t]/(total||1);
     intercept+=p*b;
     if(!t)slopes[k]+=a*p;
     else {slopes[k]+=a*p/2;slopes[d-1-k]+=a*p/2}
   }
   return {total,slopes,intercept};
 });
 const den=A[0].total+A[1].total,prob=A[0].total/den;
 function params(p){
   return [p*A[0].intercept+(1-p)*A[1].intercept,...ts.map((_,k)=>p*A[0].slopes[k]+(1-p)*A[1].slopes[k])];
 }
 const soft=params(prob),hard=params(+(prob>.5)),half=params(.5);
 return {prob,free:params(0),tied:params(1),soft};
}

module.exports={refit};
