'use strict';
// Decisions compare probability distributions for new readings, including
// an unresolved sign, rather than single samples from those distributions.
const L=require('./learn_action.cjs'),G=require('./polarity_graph.cjs'),{ar}=require('./temporal.cjs'),P=require('./prior.cjs');
const avg=P.avg,n=32;
function distance(a,b,s,t,i,j){
 const w=s*s+t*t,fac=Math.sqrt(2*s*t/w),ker=d=>Math.exp(-.25*d*d/w);
 const pair=(ker(a[0]-b[0])+ker(a[0]-b[1])+ker(a[1]-b[0])+ker(a[1]-b[1]))*.25;
 return Math.max(0,1-fac*pair/(i*j));
}
const len=(a,s)=>Math.sqrt(.5+.5*Math.exp(-.125*((a[0]-a[1])/s)**2));
function prediction(h,x){
 const a=h.b+h.a*G.run(h.g,x,h.t);
 return [a,h.loose?h.b+h.a*G.run(h.g,x,-h.t):a];
}
function evaluator(b,p){
 const old=L.evaluate(b,p),q=b.draw(n),forecast=q.map(h=>p.offers.map(x=>avg(prediction(h,x))));
 const table=[];let total=0;
 for(let i=0;i<n;i++)for(let j=0;j<i;j++){
    const loss=avg(forecast[i].map((v,k)=>(v-forecast[j][k])**2));
    table.push([i,j,loss,(q[i].id>>2)!==(q[j].id>>2),q[i].g.site!==q[j].g.site,q[i].loose!==q[j].loose]);
    total+=loss;
 }
 function evaluate(x){
   const legacy=old(x),pred=q.map(h=>prediction(h,x)),norm=pred.map((v,i)=>len(v,q[i].sigma));
   let global=0,wiring=0,site=0,prior=0,impact=0,topology=0,location=0;
   for(const [i,j,c,w,l,r] of table){
     const d=distance(pred[i],pred[j],q[i].sigma,q[j].sigma,norm[i],norm[j]);
     global+=d;impact+=d*c;
     if(w){wiring+=d;topology+=d*c}
     if(l){site+=d;location+=d*c}
     if(r)prior+=d;
   }
   const count=table.length,scale=total+1e-10;
   const ms=pred.map(avg),mu=avg(ms);
   const f=[legacy.w,legacy.raw[12],impact/scale,wiring/count,site/count,prior/count,global/count,topology/scale,location/scale,Math.abs(x[12])];
   return {x,f,mu,split:pred.slice(0,2),spread:Math.sqrt(avg(ms.map(m=>(m-mu)**2))),v:legacy.variance};
 }
 return evaluate;
}
function settings(p,t,id){
 const r=P.rng(163503+107*id+73*t),addr=p.offers[t][13];
 const rows=p.offers.map(x=>x.slice(0,13).concat(addr));
 while(rows.length<120){
    const x=ar(13,()=>2*r()-1).concat(addr),i=rows.length;
    if(i%4===0)x[12]=0;
    if(i%4===1)x[12]=i%8===1?1:-1;
    rows.push(x);
 }
 return rows;
}
function pool(b,p,t,id){
 return settings(p,t,id).map(evaluator(b,p));
}
function pick(items,policy,t){
 const scores=items.map(q=>policy==='wire'?q.f[t===0?0:1]:policy==='impact'?q.f[1]:
    policy==='clean'?q.f[2]:policy==='variance'?q.v:policy==='hybrid'?q.f[t===0?0:2]:
    policy[t].reduce((s,v,i)=>s+v*q.f[i],0));
 const best=scores.indexOf(Math.max(...scores));if(best<0)throw Error('invalid scores');
 return best;
}
module.exports={settings,pool,pick,evaluator,distance,len};
