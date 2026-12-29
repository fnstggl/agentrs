'use strict';
// Score a setting under the current particle distribution. Input sensors
// and control intensity are manipulable. Switch settings are assigned.
const V=require('./value.cjs'),G=require('./polarity_graph.cjs'),E=require('./motif_engine.cjs'),
 P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function scorer(models,p,idx,y){
 const {rows,z}=V.estimate(models,idx,y);
 let at=0,total=0;
 const particles=ar(32,l=>{
   while(at<rows.length-1&&total+rows[at].w<(l+.5)*z/32)total+=rows[at++].w;
   const {a,b,noise,col,k}=rows[at],{graph,variants}=models[k],t=graph.site?E.levels[variants.indexOf(col)]:0;
   return {k,a,b,noise,graph,t,v:ar(24,j=>a*col[8+j]+b)};
 });
 const pairs=[];
 for(let i=0;i<32;i++)for(let j=0;j<i;j++){
   const a=particles[i],b=particles[j];
   const scale=.25/(a.noise**2+b.noise**2);
   const cost=P.avg(a.v.map((v,h)=>(v-b.v[h])**2));
   pairs.push({i,j,scale,cost,same:(a.k>>2)===(b.k>>2)});
 }
 return (x,rule)=>{
   const col=particles.map(r=>r.a*G.run(r.graph,x,r.t)+r.b);
   const mu=P.avg(col),variance=P.avg(col.map(v=>(v-mu)**2));
   let impact=0;
   const all=new Float64Array(32).fill(1),local=all.slice();
   for(const {i,j,scale,cost,same} of pairs){
     const overlap=Math.exp(-scale*(col[i]-col[j])**2);
     all[i]+=overlap;all[j]+=overlap;
     if(same){local[i]+=overlap;local[j]+=overlap}
     impact+=cost*(1-overlap);
   }
   let wire=0;for(let i=0;i<32;i++)wire+=Math.log(local[i]/all[i]);
   const range=ar(4,i=>Math.max(x[i],x[i+4],x[i+8])-Math.min(x[i],x[i+4],x[i+8]));
   const coverage=P.avg(range),spread=Math.sqrt(P.avg(range.map(v=>(v-coverage)**2)));
   const features=[Math.abs(x[12]),coverage,spread,Math.min(...range),Math.max(...range)];
   const blind=require('./value_weights.json').full.blindNow.reduce((s,v,i)=>s+v*features[i],0);
   const value=rule==='blind'?blind:rule==='wire'?wire:rule==='variance'?variance:impact;
   return {value,mu,variance,alternatives:[Math.min(...col),Math.max(...col)]};
 };
}
function propose(score,p,step,rule,seed){
 const rand=P.rng(seed),zero=rule==='zero',mode=zero?'impact':rule;
 let best;
 function visit(x){
   if(zero)x[12]=0;
   const v=score(x,mode);
   if(!best||v.value>best.value)best={...v,x};
 }
 const switchID=p.offers[step][13];
 for(const x of p.offers)visit(x.slice(0,13).concat(switchID));
 if(rule==='pool')return best;
 // Four rounds of local design. Randomness is independent of the condition.
 for(let round=0;round<4;round++){
   const from=best.x;
   for(let j=0;j<24;j++){
     const next=from.slice();
     for(let i=0;i<13;i++)if(rand()<.3)next[i]=2*rand()-1;
     if(j%4===0)next[12]=0;
     visit(next);
   }
 }
 return best;
}
function investigate(h,p,buy,policy,seed){
 const rows=p.X.slice(),y=p.y.slice(),trace=[];
 for(let step=0;step<2;step++){
   const count=policy==='upfront'?8:rows.length;
   const q={...p,offers:p.offers.concat(rows.slice(8,count))};
   const models=G.compile({...h.base,p:q},h.rule);
   const score=scorer(models,p,ar(8).concat(step&&count>8?[32]:[]),y.slice(0,count));
   const rule=['pool','blind'].includes(policy)?policy:step||policy==='upfront'?'impact':policy;
   const planned=propose(score,p,step,rule,seed+123*step);
   const response=buy(planned.x);
   trace.push({...planned,response});rows.push(planned.x);y.push(response);
 }
 return {rows,y,trace};
}
module.exports={scorer,propose,investigate};
