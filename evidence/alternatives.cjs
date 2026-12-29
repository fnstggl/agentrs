'use strict';
// Keep competing estimates of an operation inside every temporal hypothesis.
const M=require('./moment.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),
 D=require('./moment_trial.cjs'),R=require('./revision.cjs'),H=require('./curve_host.cjs');
const {ar}=T;
function recover(channel){
  const first=channel.rows.slice(0,96),base=R.surface(first).p;
  if(!base.split)return {model:R.surface(channel.rows).p,rows:channel.rows};
  const post=M.estimate(first,base,channel.budget(),M.standard());
  return {...post,base,rows:first.concat(post.queries.map(v=>[...v.x,v.y]))};
}
function chol(C){
  const a=C.map(v=>v.map(()=>0));
  for(let i=0;i<a.length;i++)for(let j=0;j<=i;j++){
    let s=C[i][j];for(let k=0;k<j;k++)s-=a[i][k]*a[j][k];
    a[i][j]=i===j?Math.sqrt(Math.max(1e-12,s)):s/a[j][j];
  }
  return a;
}
function variants(post,seed,mode){
  const {model,C}=post;
  if(!C||mode==='repeat')return ar(9,()=>model);
  const L=chol(C),g=P.rng(seed),normal=()=>Math.sqrt(-2*Math.log(1-g()))*Math.cos(2*Math.PI*g());
  const out=[model];
  for(let k=0;k<4;k++){
    const z=ar(6,normal);
    const d=L.map(row=>row.reduce((s,x,j)=>s+x*z[j],0));
    // Same norm, rotated coordinates for the negative control.
    if(mode==='rotate')d.push(...d.splice(0,3));
    for(const sign of [-1,1])out.push({...model,m:model.m.map((v,i)=>v+sign*d[i])});
  }
  return out;
}
function execute(t,ops,x){
  if(typeof t==='number')return x[t];
  return D.evalNode(ops[t[0]],execute(t[1],ops,x),execute(t[2],ops,x));
}
const lag=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));
function compile(smooth,alternatives,p,full=false){
  const trees=P.language([],4).graph;
  const core=[];
  for(const [variant,m] of alternatives.entries()){
    const ops=[smooth,m];
    const shortlist=trees.map((t,i)=>{
      const values=p.X.map(x=>execute(t,ops,x));
      const u=P.avg(values),v=P.avg(p.y);
      let num=0,den=.03;
      for(let j=0;j<values.length;j++){num+=(values[j]-u)*(p.y[j]-v);den+=(values[j]-u)**2}
      return {t,ops,i,variant,merit:num*num/den,values};
    });
    if(!full)shortlist.sort((a,b)=>b.merit-a.merit);
    core.push(...shortlist.slice(0,full?576:64));
  }
  if(core.length!==576)throw Error('search budget');
  const lang={graph:core,bank:lag,G:576,H:81,N:46656};
  const map=new Map(core.map((t,i)=>[t,i]));
  const data=p.X.map((_,j)=>{
    const z=new Float64Array(46656);
    for(let k=0;k<576;k++)z[k]=core[k].values[j];
    for(let i=1;i<81;i++)z.set(z.subarray(0,576),i*576);
    return z;
  });
  const columns=ar(24,()=>new Float64Array(46656).fill(NaN));
  const offers=p.offers.map(v=>lag.map(l=>l.map((s,j)=>v[4*s+j])));
  const get=(i,j)=>{
    const z=columns[i];
    if(Number.isNaN(z[j])){
      const c=core[j%576];
      z[j]=execute(c.t,c.ops,offers[i][Math.floor(j/576)]);
    }
    return z[j];
  };
  const column=j=>{
    if(j<8)return data[j];
    const i=j-8;
    for(let a=0;a<46656;a++)get(i,a);
    return columns[i];
  };
  return (ids,y)=>{
    const s=P.fit(lang,ids.map(column),y,P.uniform(81));
    const draws=P.draws(lang,s,64);
    const programs=P.draws(lang,s,16).map(v=>({tree:T.bind(v.tree.t,v.ops),ops:v.tree.ops,variant:v.tree.variant}));
    const forecast=j=>draws.map(v=>v.a*get(j,576*v.h+map.get(v.tree))+v.b);
    return {programs,forecast,peak:Math.max(...s.marginal)};
  };
}
function choose(art,x,y,offers){
  const V=art.map(q=>D.deploy(q,x,y,offers)),mu=offers.map((_,j)=>P.avg(V.map(v=>v[j])));
  const scores=V.map(v=>P.avg(v.map((z,j)=>(z-mu[j])**2)));
  return art[scores.indexOf(Math.min(...scores))];
}
function test(read,p,w,forced=null){
  const v=T.play(p,read,j=>w.replies[j],'info',forced);
  const X=p.X.concat(p.offers),x=v.ids.map(j=>X[j]),q=choose(v.art,x,v.y,p.offers);
  const grade=(x,y)=>P.avg(D.deploy(q,x,y,w.query).map((z,j)=>(z-w.truth[j])**2));
  return {tree:q.tree,variant:q.variant,trace:v.trace,loss:[grade(x,v.y),grade(X,p.y.concat(w.replies))]};
}
function panel(i,shape,modes=['full','repeat','rotate','covariance','repair']){
  const start=Date.now(),h=H.teacher(i,shape),{public:p,twins}=h.scenario();
  const post=recover(h.channel(1)),smooth=R.surface(h.channel(0).rows).p;
  const out={};let fixed;
  for(const k of modes){
    const one=k==='full'||k==='repair';
    const model=k==='repair'&&post.C?require('./agreement.cjs').refine(post.model,post.rows,post.base):post.model;
    const read=compile(smooth,one?[model]:variants(post,i*17+8381,k),p,one);
    out[k]=twins.map((w,b)=>{
      const own=test(read,p,w);
      return {own,fixed:fixed&&['covariance','repair'].includes(k)?test(read,p,w,fixed[b]):null};
    });
    if(!fixed)fixed=out[k].map(v=>v.own.trace.map(t=>t[0]));
  }
  return {i,shape,out,lag:twins.map(w=>w.lag),ms:Date.now()-start};
}
module.exports={recover,variants,execute,compile,choose,test,panel};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i,i%2?'wave':'arc')));
