"use strict";
const {world, pair, prepare, judge, design}=require('./tied.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const sum=a=>a.reduce((v,x)=>v+x,0),mean=a=>sum(a)/a.length;
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const argmax=x=>x.reduce((m,v,i)=>v>x[m]?i:m,0);
function check(ok,tag){if(!ok)throw Error(tag)}
function rnd(seed){
  let x=seed>>>0;
  return ()=>{
    x=(x+0x6d2b79f5)>>>0;
    let v=Math.imul(x^(x>>>15),1|x);
    v^=v+Math.imul(v^(v>>>7),61|v);
    return ((v^(v>>>14))>>>0)/4294967296;
  };
}
const normal=r=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
function shuffled(n,r){
  const a=seq(n);
  for(let i=n-1;i>0;i--){let j=Math.floor(r()*(i+1)); [a[i],a[j]]=[a[j],a[i]];}
  return a;
}
function solve(A,b){
  const n=b.length,V=A.map((row,i)=>row.concat(b[i]));
  for(let i=0;i<n;i++){
    for(let j=i+1;j<n;j++)if(Math.abs(V[j][i])>Math.abs(V[i][i]))[V[j],V[i]]=[V[i],V[j]];
    check(Math.abs(V[i][i])>1e-15,'singular');
    const d=V[i][i];
    for(let k=i;k<=n;k++) V[i][k]/=d;
    for(let j=0;j<n;j++)if(j!==i){
      const t=V[j][i];
      for(let k=i;k<=n;k++)V[j][k]-=t*V[i][k];
    }
  }
  return V.map(v=>v[n]);
}
function ridge(X,y,l){
  const d=X[0].length,G=seq(d,i=>seq(d,j=>i===j?l:0)),b=seq(d,()=>0);
  for(let k=0;k<X.length;k++)for(let i=0;i<d;i++){
    b[i]+=X[k][i]*y[k]; for(let j=0;j<d;j++)G[i][j]+=X[k][i]*X[k][j];
  }
  return solve(G,b);
}
const mse=(a,b)=>mean(a.map((v,i)=>(v-b[i])**2));
const basis=(x,y)=>[1,x,y,x*y,x*x,y*y,x*x*y,x*y*y,x*x*x,y*y*y];
function op(p,a,b){
  const c=p.split && a*p.split[0]+b*p.split[1]>p.split[2]?p.right:p.left;
  return c[0]+a*(c[1]+b*c[3]+a*(c[4]+b*c[6]+a*c[8]))+b*(c[2]+b*(c[5]+a*c[7]+b*c[9]));
}

function fit(v,id,y) {
  let zz=0,zy=0,z=0,t=0,yy=0;
  const n=id.length;
  for(let i=0;i<n;i++){
    const x=v[id[i]],w=y[i];
    zz+=x*x; zy+=x*w; z+=x; t+=w; yy+=w*w;
  }
  const c=zy-z*t/n, a=c/(zz-z*z/n+.03);
  return [Math.max(0,yy-t*t/n-a*c),a,(t-z*a)/n];
}

function interval(x){
  const r=rnd(233);
  const d=seq(5000,()=>mean(x.map(()=>x[Math.floor(r()*x.length)]))).sort((a,b)=>a-b);
  return [mean(x),d[125],d[4874]];
}

// Penalize every independent coefficient, and the search over split locations.
// Polynomial order is selected too. A single response channel has no role label.
function surface(data) {
  const n=data.length;
  const X=data.map(([a,b])=>basis(a,b));
  let best=Infinity,p=null,attempts=0;
  const history=[];
  function tryFit(angle,bias,d){
    attempts++;
    const s=angle===null?null:[Math.cos(angle),Math.sin(angle),bias];
    const A=[[],[]],B=[[],[]];
    for(let i=0;i<n;i++){
      const [a,b,y]=data[i],k=s&&a*s[0]+b*s[1]>bias?1:0;
      A[k].push(X[i].slice(0,d));B[k].push(y);
    }
    if(s&&Math.min(...A.map(z=>z.length))<15)return;
    const reg=j=>ridge(A[j],B[j],.003).concat(Array(10-d).fill(0));
    const model={split:s,left:reg(0),right:s?reg(1):null};
    const rss=sum(data.map(([x,y,z])=>(op(model,x,y)-z)**2));
    const penalty=(s?2*d+2:d)*Math.log(n)+(s?2*Math.log(180):0);
    const criterion=n*Math.log(1e-12+rss/n)+penalty;
    if(criterion<best){best=criterion;p=model;}
    if(s&&d===6)history.push({criterion,angle,bias});
  }
  for(const d of [3,6,10])tryFit(null,0,d);
  for(let k=0;k<180;k++)tryFit(Math.floor(k/5)*Math.PI/36,.1*(k%5-2),6);
  const candidates=history.sort((a,b)=>a.criterion-b.criterion).slice(0,4);
  for(const q of candidates)for(let i=-3;i<=3;i++)for(let j=-3;j<=3;j++){
    if(i||j)tryFit(q.angle+i*.025,q.bias+j*.03,6);
  }
  if(p.split){
    const [a,b,h]=p.split;
    for(const d of [3,10])tryFit(Math.atan2(b,a),h,d);
  }
  return {p,attempts};
}
// Generate variants only of learned splits. All uses of a component share the edit.
function variants(ops){
  const out=[ops];
  for(let j=0;j<ops.length;j++)if(ops[j].split)for(let k=1;k<=3;k++)for(const sign of [-1,1]){
    const q=ops.slice(),split=q[j].split.slice();
    split[2]+=sign*k*.16;
    q[j]={...q[j],split};
    out.push(q);
  }
  return out;
}
function compile(views,X){
  const one=views.map(ops=>prepare(ops,X));
  return {V:one.flatMap(p=>p.v),trees:one[0].graph,views};
}
function choose(pool,id,y,probe,restrict=pool.views.length){
  const {V,trees,views}=pool,G=trees.length,N=G*restrict;
  let best=Infinity,j=-1;
  const score=new Float64Array(N),a=new Float64Array(N),b=new Float64Array(N);
  for(let i=0;i<N;i++){
    const [s,u,v]=fit(V[i],id,y);
    score[i]=s+(i>=G?.018:0);
    a[i]=u;b[i]=v;
    if(score[i]<best){best=score[i];j=i;}
  }
  const h=Math.floor(j/G),ticket={index:j,tree:trees[j%G],ops:views[h],version:h,count:N};
  if(!probe)return ticket;
  const temp=Math.max(.006,1.8*best/(y.length-2));
  const u=seq(48,()=>0),vv=u.slice();
  let mass=0;
  for(let i=0;i<N;i++){
    const w=Math.exp((best-score[i])/temp);
    if(w<1e-15)continue;
    mass+=w;
    for(let k=0;k<48;k++){
      const val=a[i]*V[i][k+8]+b[i];
      u[k]+=w*val; vv[k]+=w*val*val;
    }
  }
  const z=vv.map((x,i)=>id.includes(8+i)?-Infinity:Math.max(0,x/mass-(u[i]/mass)**2));
  const q=argmax(z);
  ticket.buy={q,forecast:a[j]*V[j][8+q]+b[j],average:u[q]/mass,variance:z[q]};
  return ticket;
}
function investigate(pool,initial,buy,schedule=null,restrict=pool.views.length){
  const id=seq(8),y=initial.slice(),trail=[],programs=[];
  for(let k=0;k<=8;k++){
    const p=choose(pool,id,y,!schedule&&k<8,restrict);
    programs.push(p);
    if(k===8)break;
    const q=schedule?schedule[k]:p.buy.q;
    check(Number.isInteger(q)&&q>=0&&q<48&&!id.includes(8+q),'invalid purchase');
    const reply=buy(q);
    trail.push({...p.buy,q,reply});id.push(8+q);y.push(reply);
  }
  return {programs,trail,id:id.slice(8).map(q=>q-8)};
}
function histories(i){
  const env=world(i);
  const fitted=env.practice.map(surface);
  return {env,ops:fitted.map(p=>p.p),tries:sum(fitted.map(p=>p.attempts))};
}

function transform(law,r,caseName){
  const val=(.12+.36*r())*(r()<.5?-1:1);
  const modified=JSON.parse(JSON.stringify(law)),[a,b,h]=law[1].split;
  if(caseName==='translated') modified[1].split[2]+=val;
  else if(caseName==='rotated'){
    modified[1].split=[a*Math.cos(val)-b*Math.sin(val),b*Math.cos(val)+a*Math.sin(val),h];
  }else check(caseName==='same','case');
  return modified;
}
function one(i,j,caseName,h,pool,baseline){
  const law=transform(h.env.law,rnd(772901+381*i+7*j),caseName);
  const {X,Y,cols,offers,seed}=pair(i,j,law);
  const d=design(X);
  function run(bank,y,ids,cap){
    return investigate(bank,y.slice(0,8),q=>y[8+q],ids,cap);
  }
  const trial=Y.map(y=>run(pool,y));
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  check(trial[0].programs[0].index===trial[1].programs[0].index&&
        same(trial[0].programs[0].buy,trial[1].programs[0].buy),'future leaked');
  return Y.map((y,k)=>{
    const live=trial[k],stop=live.id,cur=live.programs[8];
    const fixed=run(pool,y,stop,1),old=run(baseline,y,stop),dopt=run(pool,y,d);
    const staticActive=run(pool,y,null,1),oldActive=run(baseline,y);
    const swap=run(pool,Y[1-k],stop),restored=run(pool,y,stop);
    const supports=seq(8).concat(stop.map(q=>q+8));
    const erased=choose(pool,supports,supports.map(q=>y[q]),false);
    check(erased.index===cur.index,'restart');
    check(live.programs.every((p,l)=>restored.programs[l].index===p.index),'restore');
    const test=(p,ids=stop)=>judge(p,X,y,ids)[0];
    const noMove={tree:cur.tree,ops:h.ops};
    const scores={live:test(cur),freeze:test(fixed.programs[8]),prior:test(old.programs[8]),
      erased:test(erased),undo:test(noMove),swap:test(swap.programs[8]),
      held:test(live.programs[0]),dopt:test(dopt.programs[8],d),
      fixedActive:test(staticActive.programs[8],staticActive.id),priorActive:test(oldActive.programs[8],oldActive.id)};
    check(scores.erased===scores.live,'restart predictions');
    const curve=s=>[0,1,2,4,8].map(t=>test(s.programs[t],s.id.slice(0,t)));
    const cases=[live,fixed,old,dopt,staticActive,oldActive,swap,restored];
    return {i,j,k,seed,caseName,truth:cols[k],scores,curve:curve(live),control:curve(staticActive),
      original:live.programs[0].tree,final:cur.tree,version:cur.version,baseVersion:live.programs[0].version,
      steps:live.trail,informative:stop.filter(q=>offers.includes(q)).length,
      fits:sum(cases.flatMap(s=>s.programs.map(p=>p.count)))+erased.count,
      liveFits:sum(live.programs.map(p=>p.count))};
  });
}
function panel(i){
  const t=process.cpuUsage(),h=histories(i),views=variants(h.ops),rows=[];
  for(const j of [0,1]){
    const {X}=pair(i,j,h.env.law);
    const pool=compile(views,X.slice(0,56)),baseline=compile([h.env.ops],X.slice(0,56));
    for(const name of ['same','translated','rotated'])rows.push(...one(i,j,name,h,pool,baseline));
  }
  const cpu=process.cpuUsage(t);
  return {i,oldSplits:h.env.ops.map(p=>p.split),splits:h.ops.map(p=>p.split),tries:h.tries,
          versions:views.length,cpu:(cpu.user+cpu.system)/1e6,rows};
}
function summary(data){
  check(data.length===24&&data.every((b,j)=>b.i===j+100&&b.rows.length===12),'blocks');
  const result={cpu:sum(data.map(b=>b.cpu)),trained:sum(data.map(b=>b.tries)),
    oldSplitCount:[0,1].map(j=>sum(data.map(b=>+!!b.oldSplits[j]))),
    splitCount:[0,1].map(j=>sum(data.map(b=>+!!b.splits[j])))};
  for(const name of ['same','translated','rotated']){
    const rows=data.map(b=>b.rows.filter(q=>q.caseName===name));
    const flat=rows.flat();
    const x=result[name]={n:flat.length,moved:sum(flat.map(q=>+(q.version>0))),
      switched:sum(flat.map(q=>+(q.version!==q.baseVersion))),
      liveFits:sum(flat.map(q=>q.liveFits)),fits:sum(flat.map(q=>q.fits)),
      curve:seq(5,i=>mean(flat.map(q=>q.curve[i]))),control:seq(5,i=>mean(flat.map(q=>q.control[i])))};
    for(const a of Object.keys(flat[0].scores)){
      const ds=rows.map(b=>mean(b.map(q=>q.scores[a]-q.scores.live)));
      x[a]={mse:mean(flat.map(q=>q.scores[a])),delta:interval(ds),wins:ds.filter(v=>v>0).length};
    }
    x.regularizationOnly=interval(rows.map(b=>mean(b.map(q=>q.scores.prior-q.scores.freeze))));
    x.endToEndStatic=interval(rows.map(b=>mean(b.map(q=>q.scores.priorActive-q.scores.fixedActive))));
  }
  return result;
}
module.exports={surface,variants,compile,investigate,histories,transform,choose,panel,summary};
if(require.main===module){
  const [mode,...args]=process.argv.slice(2);
  if(mode==='run')for(const i of args)console.log(JSON.stringify(panel(Number(i))));
  else if(mode==='read'){
    const blocks=args.flatMap(p=>require('node:fs').readFileSync(p,'utf8').trim().split('\n').map(JSON.parse));
    console.log(JSON.stringify(summary(blocks),null,2));
  }else throw Error('run INDICES or read FILES');
}
