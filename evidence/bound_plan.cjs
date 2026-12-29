'use strict';
// Rank a proposed sequence by the remaining disagreement among plausible
// models that predict similar outcomes across the entire sequence.
const P=require('./prior.cjs'),E=require('./end_action.cjs'),G=require('./polarity_graph.cjs'),
 W=require('./group_spectrum.cjs'),{ar}=require('./temporal.cjs');
function chooseAddress(rules,addresses){
 const rel=x=>W.run(rules[0],x)*W.run(rules[1],x);
 const j=addresses.findIndex((v,i)=>i>0&&rel(v)!==rel(addresses[0]));
 return j<0?1:j;
}
function simulate(b,p,n=96){
 const hypotheses=b.draw(n);
 const predict=(h,x,sign)=>h.b+h.a*G.run(h.g,x,sign*h.t);
 const future=hypotheses.map(h=>p.offers.map(x=>{
   const left=predict(h,x,1);
   return h.loose?.5*(left+predict(h,x,-1)):left;
 }));
 const pairs=n*(n-1)/2,cost=new Float64Array(pairs),scale=new Float64Array(pairs);
 for(let i=0,k=0;i<n;i++)for(let j=0;j<i;j++,k++){
   const a=hypotheses[i],b=hypotheses[j];
   scale[k]=.5/(a.sigma*a.sigma+b.sigma*b.sigma);
   let v=0;for(let t=0;t<future[i].length;t++)v+=(future[i][t]-future[j][t])**2;
   cost[k]=v/future[i].length;
 }
 function model(x){
   const v=new Float64Array(n),w=new Float64Array(n);
   for(let i=0;i<n;i++){
     const h=hypotheses[i];v[i]=predict(h,x,1);w[i]=h.loose?predict(h,x,-1):v[i];
   }
   const a=new Float64Array(pairs);
   // Relative overlap of two mixtures of two equally probable outcomes.
   for(let i=0,k=0;i<n;i++)for(let j=0;j<i;j++,k++){
     const s=scale[k],d=v[i]-v[j],z1=Math.exp(-d*d*s);
     if(v[i]===w[i]&&v[j]===w[j]){a[k]=z1;continue}
     const u=v[i]-w[j],r=w[i]-v[j],t=w[i]-w[j];
     a[k]=.25*(z1+Math.exp(-u*u*s)+Math.exp(-r*r*s)+Math.exp(-t*t*s));
   }
   return {a,forecast:[.5*(P.avg(v)+P.avg(w)),[v[0],w[0]],[v[n-1],w[n-1]]]};
 }
 function risk(first,second,mode){
   const mass=new Float64Array(n).fill(1),value=new Float64Array(n);
   const a=first.a,b=second?.a;
   let sum=0;
   for(let i=0,k=0;i<n;i++)for(let j=0;j<i;j++,k++){
     const z=b?a[k]*b[k]:a[k],u=z*cost[k];
     mass[i]+=z;mass[j]+=z;value[i]+=u;value[j]+=u;
     sum+=u;
   }
   if(mode==='total')return sum;
   let err=0;for(let i=0;i<n;i++)err+=value[i]/mass[i];
   return err/n;
 }
 return {model,risk};
}
function search(sim,p,t,seed,mode='conditional',init=null){
 const r=P.rng(seed+91011+38819*t),budget=mode==='matched'&&t===0?240:120;
 const settings=E.settings(p,t,seed);
 const both=mode!=='matched'&&mode!=='greedy'&&t===0;
 const right=both?E.settings(p,1,seed):null;
 let best=null;
 function consider(x,y){
   const f=sim.model(x),g=y?sim.model(y):null;
   const score=sim.risk(f,g,mode);
   if(!best||score<best.score)best={x,y,score,forecast:f.forecast,other:g?.forecast};
 }
 const change=x=>{
   const y=x.slice();
   for(let i=0;i<13;i++)if(r()<.27)y[i]=2*r()-1;
   return y;
 };
 for(let j=0;j<budget;j++){
    if(j===0&&init)consider(init,null);
    else if(j<48)consider(settings[j],both?right[(37*j+7)%120]:null);
    else{
      const x=change(best.x),y=both?change(best.y):null;
      if(j%8===0)x[12]=0;
      if(y&&j%8===4)y[12]=0;
      consider(x,y);
    }
 }
 return best;
}
module.exports={simulate,search,chooseAddress};
