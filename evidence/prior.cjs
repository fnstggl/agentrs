"use strict";
// Experience shared across tasks with unknown wiring. No true operation,
// target topology, or grading label enters the investigator.
const T = require('./tied.cjs'), R = require('./revision.cjs');
const range=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const sum=a=>a.reduce((x,y)=>x+y,0), avg=a=>sum(a)/a.length;
const check=(ok,m)=>{if(!ok)throw Error(m)};
function rng(seed){
  let x=seed>>>0;
  return ()=>{x=(x+0x6d2b79f5)>>>0;let t=Math.imul(x^(x>>>15),1|x);
    t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296};
}
const noise=r=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
const vec=n=>new Float64Array(n);
const maximum=a=>a.reduce((j,x,i)=>x>a[j]?i:j,0);
function weights(log){
  const m=log[maximum(log)], p=log.map(x=>Math.exp(x-m)), z=sum(p);
  return p.map(x=>x/z);
}
function move(ops,angle,offset) {
  const co=Math.cos(angle),si=Math.sin(angle);
  return ops.map(p=>{
    if(!p.split)return p;
    const [a,b,h]=p.split;
    return {...p,split:[co*a-si*b,si*a+co*b,h+offset]};
  });
}
function programs(n) {
  // Compose the two recovered operations. All input permutations, both
  // orientations of an unbalanced root and the balanced case.
  const out=[];
  function grow(arr) {
    if(arr.length<n) {
      for(let k=0;k<4;k++)if(!arr.includes(k))grow([...arr,k]);
      return;
    }
    const [a,b,c,d]=arr;
    for(const x of [0,1])for(const y of [0,1]){
      if(n===3)out.push([x,[y,a,b],c],[x,a,[y,b,c]]);
      else for(const z of [0,1])
        out.push([x,[y,a,b],[z,c,d]],[x,[y,[z,a,b],c],d],[x,a,[y,b,[z,c,d]]]);
    }
  }
  grow([]);
  return out;
}
function run(t,ops,x){
  if(typeof t==='number')return x[t];
  const a=run(t[1],ops,x), b=run(t[2],ops,x), p=ops[t[0]];
  const c=p.split && a*p.split[0]+b*p.split[1]>p.split[2]?p.right:p.left;
  return c[0]+a*(c[1]+b*c[3]+a*(c[4]+b*c[6]+a*c[8]))+b*(c[2]+b*(c[5]+a*c[7]+b*c[9]));
}
function language(ops,n) {
  const theta=range(9,i=>(i-4)*.11), graph=programs(n);
  const bank=theta.flatMap(a=>theta.map(b=>move(ops,a,b)));
  return {bank,graph,H:bank.length,G:graph.length,N:bank.length*graph.length};
}
function compile(lang,inputs) {
  const {N,G,bank,graph}=lang;
  return inputs.map(x=>{
    const col=vec(N);
    for(let j=0;j<N;j++)col[j]=run(graph[j%G],bank[Math.floor(j/G)],x);
    return col;
  });
}
// Latent readout over jointly competing graph and operation hypotheses.
function evidence(lang,Z,y) {
  const {N,G,H}=lang,n=y.length,t=sum(y), yy=sum(y.map(x=>x*x));
  const a=vec(N),b=vec(N),loss=vec(N),log=vec(N);
  let best=Infinity;
  for(let j=0;j<N;j++){
    let u=0,r=0,q=0;
    for(let i=0;i<n;i++){let z=Z[i][j];u+=z;r+=z*y[i];q+=z*z}
    let c=r-u*t/n;
    a[j]=c/(q-u*u/n+.03);b[j]=(t-u*a[j])/n;
    loss[j]=Math.max(0,yy-t*t/n-a[j]*c);
    best=Math.min(best,loss[j]);
  }
  const temp=Math.max(.005,1.6*best/(n-2));
  const base=vec(H);
  for(let j=0;j<N;j++){
    log[j]=Math.exp(-(loss[j]-best)/temp);
    base[Math.floor(j/G)]+=log[j];
  }
  return {a,b,likelihood:log,base,G,H};
}
function condition({a,b,likelihood,base,G,H},prior){
  const marginal=base.map((z,j)=>z*prior[j]);
  const total=sum(marginal);
  check(total>0 && Number.isFinite(total),'empty posterior');
  for(let j=0;j<H;j++)marginal[j]/=total;
  return {a,b,likelihood,marginal,base};
}
function fit(lang,Z,y,prior){
  return condition(evidence(lang,Z,y),prior);
}
function draws(lang,state,K=96){
  const {likelihood,marginal,base,a,b}=state,{G,H,bank,graph}=lang;
  let h=0, before=0;
  return range(K,l=>{
    const u=(l+.5)/K;
    while(before+marginal[h]<u&&h+1<H)before+=marginal[h++];
    let j=h*G, v=(u-before)*base[h]/marginal[h];
    while(v>likelihood[j]&&j+1<(h+1)*G)v-=likelihood[j++];
    return {tree:graph[j%G],ops:bank[h],h,a:a[j],b:b[j]};
  });
}
// Project out conditional variance from unresolved local wiring.
function forecasts(sample,x) {
  let total=0,sq=0,local=0,h=-1,u=0,n=0;
  for(const item of sample){
    if(item.h!==h){
      if(n)local+=u*u/n;
      h=item.h;u=0;n=0;
    }
    const v=item.a*run(item.tree,item.ops,x)+item.b;
    total+=v;sq+=v*v;u+=v;n++;
  }
  local+=u*u/n;
  const mu=total/sample.length,between=Math.max(0,local/sample.length-mu*mu);
  const within=Math.max(0,(sq-local)/sample.length);
  return {mu,between,within,spread:between+within};
}
function ask(sample,r,mode){
  let best=-Infinity,chosen;
  for(let i=0;i<64;i++){
    const x=range(4,()=>r()*2-1);
    if(i>=32) {
      const j=Math.floor(r()*4);
      for(let q=0;q<4;q++)if(q!==j)x[q]=chosen.x[q];
    }
    const f=forecasts(sample,x);
    const score=mode==='isolate'?f.between/(.008+f.within):mode==='random'?-i:f.spread;
    if(score>best){best=score;chosen={x,...f}}
  }
  return chosen;
}
function exportSet(lang,state){
  return draws(lang,state,16).map(({tree,ops})=>({tree,ops}));
}
function predict(set,X,y,Q) {
  const p=vec(Q.length);
  for(const item of set){
    const q=T.deploy(item,X,y,Q);
    for(let j=0;j<p.length;j++)p[j]+=q[j]/set.length;
  }
  return p;
}
function uniform(H){return vec(H).fill(1/H)}
function episode(lang,prior,start,measure,seed,mode,forced=null) {
  const X=start.X.slice(),y=start.y.slice(),Z=compile(lang,X),r=rng(seed);
  const trace=[],artifacts=[];
  let state;
  for(let t=0;t<=4;t++){
    state=fit(lang,Z,y,prior);
    artifacts.push(exportSet(lang,state));
    if(t===4)break;
    const sample=draws(lang,state);
    let proposal=ask(sample,r,mode);
    if(forced)proposal={x:forced[t],...forecasts(sample,forced[t])};
    const reply=measure(proposal.x.slice());
    trace.push({...proposal,reply});
    X.push(proposal.x); y.push(reply); Z.push(...compile(lang,[proposal.x]));
  }
  return {trace,artifacts,posterior:state.marginal,X,y};
}

// Host. Exercise one shared change on three-input training programs,
// then grade previously unseen four-input programs with fresh readouts.
function make(ops,n,seed) {
  const r=rng(seed),g=programs(n), tree=g[Math.floor(r()*g.length)];
  const gain=(r()<.5?-1:1)*(.7+.7*r()), bias=r()-.5;
  const answer=x=>gain*run(tree,ops,x)+bias+.03*noise(r);
  const inputs=m=>range(m,()=>range(4,()=>2*r()-1));
  const X=inputs(8),y=X.map(answer);
  const more=inputs(20),extra=more.map(answer);
  const query=inputs(96),truth=query.map(answer);
  const errors=range(4,()=>.03*noise(r));
  function open(){
    let count=0;
    return x=>{
      check(x.length===4 && x.every(z=>Number.isFinite(z)&&Math.abs(z)<=1)&&count<4,'budget');
      return gain*run(tree,ops,x)+bias+errors[count++];
    };
  }
  return {start:{X,y},open,more,extra,query,truth};
}
function practice(L,tasks,seed,mode,duplicate=false){
  let p=uniform(L.H);
  const log=[],path=[];
  for(let t=0;t<tasks.length;t++){
    const host=tasks[duplicate?0:t];
    const fixed=duplicate && t>0;
    // Match all scoring work. Replay the first four measured inputs as
    // well as the initial eight, with the same replies in the same order.
    const state=episode(L,p,host.start,host.open(),seed+t,mode,fixed?log[0].map(x=>x.x):null);
    p=state.posterior;
    log.push(state.trace);
    path.push(p);
  }
  return {path,log};
}
function score(set,X,y,h){
  const p=predict(set,X,y,h.query);
  return avg(h.truth.map((z,i)=>(z-p[i])**2));
}
function mix(p,rate) {return p.map(z=>(1-rate)*z+rate/p.length)}
function summarize(P){
  return {max:Math.max(...P),mass:1/sum(P.map(x=>x*x)),winner:maximum(P)};
}
function audition(L,h,priors,seed) {
  const live=episode(L,priors.live,h.start,h.open(),seed,'spread');
  const X=live.X.concat(h.more),y=live.y.concat(h.extra);
  const Z=compile(L,X),loss={},active=[],original=[];
  const cache=new Map([8,9,10,11,12,32].map(n=>[n,evidence(L,Z,y.slice(0,n))]));
  for(const [k,p] of Object.entries(priors)){
    const out=loss[k]=[];
    for(const n of [8,9,10,11,12,32]){
      const state=condition(cache.get(n),p);
      const set=exportSet(L,state);
      out.push(score(set,X.slice(0,n),y.slice(0,n),h));
      if(k==='live'){
        if(n<=12)check(JSON.stringify(set)===JSON.stringify(live.artifacts[n-8]),'restart');
        const first=live.artifacts[0];
        original.push(score(first,X.slice(0,n),y.slice(0,n),h));
        active.push({changed:set.filter((item,i)=>JSON.stringify(item.tree)!==JSON.stringify(first[i].tree)).length,
          belief:summarize(state.marginal)});
      }
    }
  }
  loss.locked=original;
  const trials={};
  for(const k of ['baseline','spread']){
    const s=episode(L,priors[k],h.start,h.open(),seed,'spread');
    const v=s.artifacts.map((art,l)=>score(art,s.X.slice(0,8+l),s.y.slice(0,8+l),h));
    check(v[0]===loss[k][0],'initial mismatch');
    trials[k]={loss:v,trace:s.trace};
  }
  return {loss,active,trace:live.trace,trials};
}
function scenario(i) {
  const h=R.histories(i),rand=rng(120511+371*i);
  const delta=()=> (.14+.27*rand())*(rand()<.5?1:-1);
  const a=delta(),b=delta(), o=move(h.env.law,a,b);
  const tasks=range(4,k=>make(o,3,15089331+73*i+k));
  const tests=[o,o,move(h.env.law,-a,-b)].map((law,j)=>make(law,4,33922421+53*i+j));
  return {L:language(h.ops,3),D:language(h.ops,4),tasks,tests,tries:h.tries};
}
function panel(i) {
  const t=Date.now(),{L,D,tasks,tests,tries}=scenario(i);
  const train=mode=>practice(L,tasks,951312+17*i,mode);
  const A=train('isolate'),B=train('spread'),C=train('random'),E=practice(L,tasks,951312+17*i,'isolate',true);
  const ms=Date.now()-t;
  check(JSON.stringify(A.log[0])===JSON.stringify(E.log[0]),'replay start');
  for(const q of E.log)check(q.every((f,j)=>f.reply===E.log[0][j].reply&&JSON.stringify(f.x)===JSON.stringify(E.log[0][j].x)),'replay');
  const soft=P=>mix(P.path.at(-1),.15);
  const priors={live:soft(A),rigid:A.path.at(-1),baseline:uniform(D.H),spread:soft(B),random:soft(C),replay:soft(E),one:mix(A.path[0],.15),two:mix(A.path[1],.15)};
  const rows=tests.map((h,j)=>audition(D,h,priors,5111132+i*17+j));
  return {i,ms,wall:Date.now()-t,tries,practice:A.log,belief:A.path.map(summarize),rows};
}
module.exports={panel,scenario,make,fit,practice,score,predict,compile,language,episode,move,uniform,mix,exportSet,draws,forecasts,rng,avg,run};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(panel(Number(id))));
