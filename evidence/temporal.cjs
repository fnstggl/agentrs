'use strict';
// Learn temporal programs from settled demonstrations and controlled transients.
// Each leaf can read any one of a channel's available time steps. Time zero
// is the current reading. Hosts keep the query responses private.
const P=require('./prior.cjs'),I=require('./inverse.cjs'),R=require('./revision.cjs');
const ar=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const mean=P.avg, sq=x=>x*x;
function host(i,H=3,practice=false){
  const a=R.histories(i),u=P.rng(9600+39*i),f=()=>2*u()-1;
  const noise=()=>.03*Math.sqrt(-2*Math.log(1-u()))*Math.cos(2*Math.PI*u());
  const D=P.language(a.ops,4).graph;
  const g=D[Math.floor(u()*D.length)];
  const assign=ar(4,()=>Math.floor(u()*H));
  const perm=ar(4);
  for(let j=3;j>0;j--){const k=Math.floor(u()*(j+1));[perm[k],perm[j]]=[perm[j],perm[k]]}
  // The twin varies the lag of each read, preserving the settled response.
  const other=assign.map(v=>(v+1+Math.floor(u()*(H-1)))%H);
  const gain=(u()<.5?1:-1)*(.7+.7*u()),bias=f()/2;
  const X=ar(8,()=>{const v=ar(4,f);return ar(H,()=>v).flat()});
  const offers=ar(24,()=>{
    const v=ar(4,f),k=Math.floor(u()*4)+1,order=perm.slice();
    for(let j=3;j>0;j--){const k=Math.floor(u()*(j+1));[order[k],order[j]]=[order[j],order[k]]}
    return ar(4*H,j=>j>=4&&order.indexOf(j%4)<k?f():v[j%4]);
  });
  const query=ar(96,()=>ar(4*H,f)),all=X.concat(offers,query),err=all.map(noise);
  const twins=[assign,other].map(lag=>{
    const y=all.map((x,j)=>bias+gain*P.run(g,a.env.law,lag.map((l,k)=>x[4*l+k]))+err[j]);
    return {first:y.slice(0,8),replies:y.slice(8,32),query,truth:y.slice(32),lag};
  });
  if(JSON.stringify(twins[0].first)!==JSON.stringify(twins[1].first))throw Error('different prefix');
  return {public:{X,offers,y:twins[0].first},twins,ops:a.ops,componentFits:a.tries};
}
function bind(t,lag){
  if(typeof t==='number')return t+4*lag[t];
  return [t[0],bind(t[1],lag),bind(t[2],lag)];
}
const zero={w:[0,0,0],centers:[]};
function compile(ops,p,H){
  const graph=P.language(ops,4).graph,G=graph.length;
  const bank=ar(H**4,i=>ar(4,j=>Math.floor(i/H**j)%H));
  const lang={bank,graph,G,H:bank.length,N:G*bank.length};
  const x=p.X.concat(p.offers);
  const tables=x.map((v,r)=>{
    const a=new Float64Array(lang.N);
    for(let h=0;h<bank.length;h++){
      if(r<8 && h){a.set(a.subarray(0,G),h*G);continue}
      const input=bank[h].map((s,j)=>v[j+4*s]);
      for(let k=0;k<G;k++)a[h*G+k]=P.run(graph[k],ops,input);
    }
    return a;
  });
  const graphId=new Map(graph.map((g,k)=>[g,k]));
  return function read(ids,y){
    const state=P.fit(lang,ids.map(j=>tables[j]),y,P.uniform(bank.length));
    const draws=n=>P.draws(lang,state,n);
    const samples=draws(64);
    const forecast=id=>samples.map(v=>v.a*tables[8+id][v.h*G+graphId.get(v.tree)]+v.b);
    const programs=draws(16).map(v=>({tree:bind(v.tree,v.ops),ops,law:zero}));
    return {forecast,programs,peak:Math.max(...state.marginal)};
  };
}
// Candidate utility from the reduction in uncertainty over other inputs.
// For each possible response sample, predict how the ensemble would change.
function rank(state,free){
  const vals=free.map(state.forecast);
  const varOf=a=>{const m=mean(a);return mean(a.map(v=>sq(v-m)))};
  const spread=vals.map(varOf);
  const K=vals[0].length;
  const dist=new Float64Array(K*K);
  for(let i=0;i<K;i++)for(let j=0;j<i;j++){
    let d=0;
    for(const v of vals)d+=Math.min(.25,sq(v[i]-v[j]));
    dist[i*K+j]=d/vals.length;
  }
  return vals.map((v,t)=>{
    let info=0,similar=0,votes=0;
    for(let i=0;i<K;i++){
      let count=1;
      for(let j=0;j<K;j++)if(i!==j){
        const gap=sq(v[i]-v[j]);
        if(j<i)info+=dist[i*K+j]*gap/(gap+.01);
        count+=Math.exp(-gap/.01);
      }
      similar+=Math.log(K/count)/K;
      votes+=(1-count/K)/K;
    }
    info/=K*(K-1)/2;
    const mu=mean(v),variance=spread[t];
    return {id:free[t],mu,variance,info,similar,votes,features:[Math.log(variance+.0001),Math.log(info+.00001),similar,votes,Math.sqrt(variance),Math.log(1+variance),state.peak*similar]};
  });
}
function pick(choices,policy){
  const score=c=>Array.isArray(policy)?c.features.reduce((s,x,i)=>s+x*policy[i],0):policy==='random'?0:c[policy];
  return choices.reduce((a,b)=>score(b)>score(a)+1e-12?b:a);
}
function play(p,read,buy,policy,forced=null,collect=null){
  const ids=ar(8),free=ar(24),y=p.y.slice(),trace=[];
  let state=read(ids,y),initial=state;
  for(let t=0;t<4;t++){
    const choices=rank(policy==='batch'?initial:state,free);
    if(collect)collect({choices,ids:ids.slice(),y:y.slice(),state});
    const c=forced?choices.find(v=>v.id===forced[t]):pick(choices,policy==='batch'?'info':policy);
    if(!c)throw Error('invalid purchase');
    free.splice(free.indexOf(c.id),1);
    const reply=buy(c.id);
    trace.push([c.id,c.mu,c.variance,reply]);
    ids.push(8+c.id);y.push(reply);
    state=read(ids,y);
  }
  return {ids,y,trace,art:state.programs,initial:initial.programs};
}
module.exports={host,bind,compile,rank,pick,play,ar};
