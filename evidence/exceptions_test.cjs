'use strict';
const {state}=require('./exceptions.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
const rand=P.rng(984125);
let count=0,max=0;
for(const n of [8,16,32])for(let trial=0;trial<10;trial++){
 const x=ar(n,()=>trial?2*rand()-1:1),y=x.map(z=>.3+.7*z+(rand()-.5)*.1);
 y[trial%n]+=.75;
 state(x,y,0,(i,j,log,a,b)=>{
    const w=x.map((_,k)=>k===i||k===j?.01:1),num=w.reduce((s,t)=>s+t,0);
    const avg=z=>z.reduce((s,t,k)=>s+t*w[k],0)/num,u=avg(x),v=avg(y);
    const d=.003+num*avg(x.map(t=>(t-u)**2)),s=num*avg(x.map((t,k)=>(t-u)*(y[k]-v)))/d,q=v-s*u;
    const err=.003*s*s+num*avg(x.map((t,k)=>(s*t+q-y[k])**2));
    const prior=i<0?.5:j<0?.35/n:.30/(n*(n-1));
    const ref=Math.log(prior)-.5*Math.log(d*num/n*(i<0?1:j<0?100:10000))-.5*(n+3)*Math.log(.016+err);
    max=Math.max(max,Math.abs(ref-log),Math.abs(a-s),Math.abs(b-q));count++;
 });
}
if(!(max<1e-8)||count!==7030)throw Error(JSON.stringify({count,max}));
console.log(JSON.stringify({count,max}));
