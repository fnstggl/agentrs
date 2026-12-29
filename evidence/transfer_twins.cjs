'use strict';
// The host alone knows which programs agree. Only interfaces below are
// passed to the investigator. The two recipients share their initial state.
const P=require('./prior.cjs'),I=require('./inverse.cjs'),V=require('./inverse_fast.cjs'),R=require('./revision.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
function host(i){
  const a=R.histories(i),D=P.language(a.ops,4).graph;
  const r=P.rng(56131+13*i),shift=()=> (.14+.27*r())*(r()<.5?1:-1);
  const ops=P.move(a.env.law,shift(),shift()),delta=(.25+.25*r())*(r()<.5?-1:1);
  const u=P.rng(98455+37*i),x=()=>seq(4,()=>2*u()-1);
  const noise=()=>.03*Math.sqrt(-2*Math.log(1-u()))*Math.cos(2*Math.PI*u());
  const has=t=>typeof t!=='number'&&(t[0]===1||has(t[1])||has(t[2]));
  const possible=D.filter(has),tree=possible[Math.floor(u()*possible.length)];
  const gain=(u()<.5?-1:1)*(.7+.7*u()),bias=u()-.5;
  function run(t,z,j){
    if(typeof t==='number')return z[t];
    const a=run(t[1],z,j),b=run(t[2],z,j),op=ops[t[0]];
    if(!op.split||!j)return P.run([0,0,1],[op],[a,b]);
    const [v,w,c]=op.split;
    const h=c+delta*.56*Math.sin(4.5*(w*a-v*b));
    return P.run([0,0,1],[{...op,split:[v,w,h]}],[a,b]);
  }
  const label=(z,j)=>gain*run(tree,z,j)+bias;
  const X=[],y=[];
  let rejected=0;
  while(X.length<8){
    const z=x();
    if(label(z,0)!==label(z,1)){
      if(++rejected>10000)throw Error('prefix');
      continue;
    }
    X.push(z);y.push(label(z,0)+noise());
  }
  // Independent offers and queries. Do not filter by future disagreement.
  const offers=seq(24,x),err=seq(24,noise),query=seq(96,x),qe=seq(96,noise);
  const twins=seq(2,j=>({replies:offers.map((z,k)=>label(z,j)+err[k]),
    query,truth:query.map((z,k)=>label(z,j)+qe[k])}));
  return {X,y,offers,twins,rejected};
}
function train(i){
  const a=I.env(i,'straight'),b=I.env(i,'ripple');
  const get=e=>I.learn(e.L,e.ops,e.tasks).law;
  const seed=36127+i;
  const bank=[...I.sample(get(a),seed,40),...I.sample(get(b),seed,40)];
  return {ops:a.ops,graph:a.D,bank};
}
function prepare(model,h){
  const {graph,ops,bank}=model,G=graph.length,H=bank.length;
  const lang={graph,bank,G,H,N:G*H},d=V.dag(graph),laws=bank.map(V.compile);
  const z=h.X.concat(h.offers).map(x=>{
    const v=new Float64Array(lang.N);
    for(let j=0;j<H;j++)V.render(d,ops,laws[j],x,v,j*G);
    return v;
  });
  return (idx,y)=>{
    const s=P.fit(lang,idx.map(k=>z[k]),y,P.uniform(H));
    const mass=s.marginal.slice(40).reduce((a,b)=>a+b,0);
    const art=P.draws(lang,s,16).map(v=>({tree:v.tree,ops,law:v.ops}));
    const samples=P.draws(lang,s,64);
    return {art,mass,forecast:k=>samples.map(v=>v.a*z[k+8][v.h*G+graph.indexOf(v.tree)]+v.b)};
  };
}
// Heuristic for reducing disagreement across the remaining pool.
// Compare all 64 hypotheses with a bounded soft test for distinguishability.
// A single extreme outlier can dominate variance yet change very few beliefs.
function choose(state,free,mode,forced){
  const p=free.map(state.forecast),N=p[0].length;
  const pairs=[];
  for(let i=0;i<N;i++)for(let j=0;j<i;j++){
    let diff=0;
    for(const a of p)diff+=Math.min(.25,(a[i]-a[j])**2);
    pairs.push([i,j,diff/p.length]);
  }
  const scores=p.map((v,k)=>{
    const mu=P.avg(v),variance=P.avg(v.map(x=>(x-mu)**2));
    let info=0;
    for(const [i,j,w] of pairs){
      const gap=(v[i]-v[j])**2;
      info+=w*gap/(gap+.01);
    }
    info/=pairs.length;
    const merit=mode==='random'?-k:mode==='variance'?variance:info;
    return {id:free[k],mu,variance,info,merit};
  });
  if(forced!==undefined)return scores.find(q=>q.id===forced);
  return scores.reduce((a,b)=>b.merit>a.merit?b:a);
}
function play(read,y0,buy,mode,forced=null){
  const idx=seq(8),y=y0.slice(),free=seq(24),trace=[];
  let s=read(idx,y);
  const initial=s.art,frozen=s;
  for(let t=0;t<8;t++){
    const q=choose(mode==="batch"?frozen:s,free,mode,forced?.[t]);
    const id=forced?forced[t]:q.id;
    if(!free.includes(id))throw Error('duplicate');
    free.splice(free.indexOf(id),1);
    const reply=buy(id);
    trace.push({id,pred:q.mu,variance:q.variance,info:q.info,mass:mode==="batch"?frozen.mass:s.mass,reply});
    idx.push(id+8);y.push(reply);
    s=read(idx,y);
  }
  return {initial,art:s.art,trace,mass:s.mass,idx,y};
}
function panel(i){
  const t=Date.now(),h=host(i),m=train(i),trained=Date.now(),read=prepare(m,{X:h.X,offers:h.offers});
  const data=h.X.concat(h.offers);
  const blank=prepare({...m,bank:I.sample(I.construct([]),36127+i,80)},{X:h.X,offers:h.offers});
  const out=h.twins.map((world,j)=>{
    const other=h.twins[1-j],all=h.y.concat(world.replies);
    const own=k=>world.replies[k],cross=k=>other.replies[k];
    const results={};
    const score=(name,run)=>{
      const {initial,art,trace,idx,y,mass}=run,X=idx.map(k=>data[k]);
      results[name]={eight:I.score(initial,h.X,h.y,world),sixteen:I.score(art,X,y,world),
        locked:I.score(initial,X,y,world),common:I.score(art,data,all,world),
        mass,trace,trees:art.map(v=>m.graph.indexOf(v.tree))};
    };
    for(const k of ['info','variance','random','batch'])score(k,play(read,h.y,own,k));
    // Deliberately sever feedback only to future questions, then refit from truthful replies.
    const otherRun=play(read,h.y,cross,'info'),fixed=otherRun.trace.map(v=>v.id);
    score('cross',play(read,h.y,own,'info',fixed));
    const chosen=results.info.trace.map(x=>x.id);
    score('blank',play(blank,h.y,own,'info',chosen));
    const crossed=I.score(otherRun.art,data,all,world);
    const decisionOnly=read(seq(8).concat(chosen.map(x=>8+x)),h.y.concat(chosen.map(cross)));
    const wrong=I.score(decisionOnly.art,data,all,world);
    const restart=read(seq(32),all);
    return {wrong,crossed,restart:I.score(restart.art,data,all,world),results};
  });
  return {i,rejected:h.rejected,disagreements:h.twins[0].replies.filter((x,k)=>x!==h.twins[1].replies[k]).length,
    ms:Date.now()-t,setup:trained-t,out};
}
module.exports={host,train,prepare,choose,play,panel};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i)));
