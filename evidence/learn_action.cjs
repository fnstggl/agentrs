'use strict';
const G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
const n=32,features=6;
function evaluate(belief,p){
 const samples=belief.draw(n),step=belief.X.length-8;
 const a=samples.map(q=>{
   const predict=(x,t)=>q.b+q.a*G.run(q.g,x,t);
   const mean=x=>q.loose?(predict(x,q.t)+predict(x,-q.t))/2:predict(x,q.t);
   return {...q,wiring:q.id>>2,probe:x=>predict(x,q.t),f:p.offers.map(mean)};
 });
 return particles(a);
}
function particles(a){
 if(a.length!==n)throw Error('particle count');
 const costs=[],scale=[],same=[],site=[],prior=[];
 for(let i=0;i<n;i++)for(let j=0;j<i;j++){
   const u=a[i],v=a[j];
   costs.push(P.avg(u.f.map((z,l)=>(z-v.f[l])**2)));
   scale.push(.25/(u.sigma*u.sigma+v.sigma*v.sigma));
   same.push(u.wiring===v.wiring);site.push(u.g.site===v.g.site);prior.push(u.loose===v.loose);
 }
 const normal=costs.reduce((x,y)=>x+y,0)+1e-10;
 const base=[same,site,prior].map(tag=>Math.log((2*tag.filter(Boolean).length+n)/(n*n)));
 function evaluatePoint(x){
   const v=a.map(q=>q.probe(x)),mu=P.avg(v),variance=P.avg(v.map(u=>(u-mu)**2));
   const total=new Float64Array(n).fill(1),wire=total.slice(),loc=total.slice(),reuse=total.slice();
   let impact=0,local=0,change=0,seen=0;
   for(let i=0,k=0;i<n;i++)for(let j=0;j<i;j++,k++){
     const d=v[i]-v[j],overlap=Math.exp(-scale[k]*d*d);
     total[i]+=overlap;total[j]+=overlap;
     if(same[k]){wire[i]+=overlap;wire[j]+=overlap}
     if(site[k]){loc[i]+=overlap;loc[j]+=overlap}
     if(prior[k]){reuse[i]+=overlap;reuse[j]+=overlap}
     const value=(1-overlap)*costs[k];
     impact+=value;if(!same[k])local+=value;
     if(!site[k])change+=value;
     seen+=1-overlap;
   }
   let entropy=0,w=0,l=0,r=0;
   for(let i=0;i<n;i++){
     entropy+=Math.log(n/total[i]);w+=Math.log(wire[i]/total[i]);
     l+=Math.log(loc[i]/total[i]);r+=Math.log(reuse[i]/total[i]);
   }
   w=w/n-base[0];l=l/n-base[1];r=r/n-base[2];
   const ranges=ar(4,i=>Math.max(x[i],x[i+4],x[i+8])-Math.min(x[i],x[i+4],x[i+8]));
   const blind=[Math.abs(x[12]),Math.min(...ranges),Math.max(...ranges),P.avg(ranges),Math.abs(x[12])<1e-8?1:0,
      P.avg(x.slice(0,12).map(Math.abs))];
   const raw=[...blind,w,l,r,entropy/n,Math.log1p(variance/.01),Math.sqrt(variance),
       impact/normal,local/normal,change/normal,Math.log1p(impact/5),seen/costs.length,Math.abs(mu),Math.max(...v)-Math.min(...v)];
   return {raw,w,impact,mu,variance,bounds:[Math.min(...v),Math.max(...v)]};
 }
 return evaluatePoint;
}
function score(v,policy,step){
 if(policy==='wire')return step===0?v.w:v.impact;
 if(policy==='impact')return v.impact;
 if(policy==='variance')return v.variance;
 const weights=policy[step===0?0:step<3?1:2];
 return weights.reduce((s,t,j)=>s+t*v.raw[j],0);
}
function design(evaluate,p,step,policy,seed){
 const r=P.rng(seed),switchID=p.offers[step][13];let best;
 function consider(x){
   if(policy==='zero'&&step===0)x[12]=0;
   const q=evaluate(x),value=score(q,policy==='zero'?'impact':policy,step);
   if(!best||value>best.value)best={...q,x,value};
 }
 for(const v of p.offers)consider(v.slice(0,13).concat(switchID));
 for(let round=0;round<4;round++){
   const x=best.x;
   for(let j=0;j<24;j++){
     const y=x.slice();
     for(let i=0;i<13;i++)if(r()<.3)y[i]=2*r()-1;
     if(j%4===0)y[12]=0;
     consider(y);
   }
 }
 return best;
}
module.exports={evaluate,score,design,features,particles};
