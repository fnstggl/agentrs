'use strict';
// No SQLite target outcomes, profile IDs or test labels here. Prior work
// tables come from 96 different databases, over a fixed query catalogue.
const P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),L=require('./learn_action.cjs'),
 W=require('./learn_weights.json');
const sd=.12,transform=v=>.5*Math.log(v)-2;
const relational=w=>w.map(row=>row.map((x,k)=>k<6?0:x));
const policies={raw:W.full,relation:relational(W.full),short:relational(W.short),blind:W.blind,
  guess:relational(W.full),pooled:relational(W.pooled),impact:'impact',wire:'wire',variance:'variance'};
const names=[...Object.keys(policies),'random','lookahead'];
function build(queries,base){
 const work=base.map(b=>b.work[0].map((_,j)=>P.avg(b.work.map(z=>z[j])))),mu=work.map(z=>z.map(transform));
 const x=queries.slice(0,24).flatMap(q=>[0,1].map(route=>[
   ...q.map(a=>a/49.5-1),...ar(3,i=>(q[i*2+1]-q[i*2]+1)/50-1),
   ...ar(3,i=>(q[i*2+1]+q[i*2])/99-1),2*route-1]));
 const score=(weights,targets=112)=>ar(targets,i=>weights.reduce((s,w,j)=>s+w*work[j][i],0));
 function weights(log){
    const peak=Math.max(...log),raw=log.map(t=>Math.exp(t-peak)),sum=raw.reduce((a,b)=>a+b);
    return raw.map(t=>t/sum);
 }
 const update=(log,id,y)=>log.map((v,j)=>v-2.5*Math.log1p(((y-mu[j][id])/sd)**2/4));
 function particles(dist){
   let j=0,left=0;
   return ar(32,k=>{
     while(j<31&&left+dist[j]<(k+.5)/32)left+=dist[j++];
     const b=base[j],m=mu[j];
     return {wiring:b.index,g:{site:b.side},loose:!!b.dependent,sigma:sd,
       probe:v=>m[v[13]],f:m.slice(0,48)};
   });
 }
 // Approximate expected value of information for route selection.
 // Average the best posterior predicted cost over a discretized reply.
 function lookahead(dist){
   const bins=36;
   const bell=mu.map(m=>m.slice(0,48).map(v=>{
     const raw=ar(bins,i=>(1+((v+2-i*.125)/sd)**2/4)**-2.5);
     const norm=raw.reduce((s,t)=>s+t);
     return raw.map(z=>z/norm);
   }));
   return id=>{
     let cost=0;
     for(let k=0;k<bins;k++){
       const w=dist.map((v,j)=>v*bell[j][id][k]),v=score(w,48);
       for(let i=0;i<48;i+=2)cost+=Math.min(v[i],v[i+1]);
     }
     return -cost;
   };
 }
 function run(name,buy,seed){
   const random=P.rng(seed),taken=[],replies=[],decisions={};
   let log=ar(32,()=>0),planning=log;
   function decide(n){
     const expected=score(weights(log));
     decisions[n]=ar(32,k=>+(expected[49+2*k]<expected[48+2*k]));
   }
   decide(0);
   for(let t=0;t<8;t++){
     const dist=weights(planning),q=L.particles(particles(dist));
     const extra=name==='lookahead'?lookahead(dist):null;
     let high=-Infinity,id,forecast;
     for(let i=0;i<48;i++){
       if(taken.includes(i))continue;
       const a=q(x[i].concat(i));
       const value=name==='random'?random():extra?extra(i):L.score(a,policies[name],t);
       if(value>high){high=value;id=i;forecast=a.mu}
     }
     taken.push(id);
     const actual=buy(id);replies.push(actual);
     log=update(log,id,transform(actual));
     planning=name==='guess'?update(planning,id,forecast):log;
     if([1,2,4,8].includes(t+1))decide(t+1);
   }
   return {taken,replies,decisions};
 }
 return {run};
}
module.exports={build,names};
