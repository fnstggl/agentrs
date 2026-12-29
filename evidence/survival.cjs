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


const R=require('./revision.cjs');
const avg=mean;
const argmin=a=>a.reduce((j,v,i)=>v<a[j]?i:j,0);
const exec=(t,x,p)=>Number.isInteger(t)?x[t]:op(p[t[0]],exec(t[1],x,p),exec(t[2],x,p));
const near=(x,y)=>Math.abs(x-y)<1e-8;
const equal=(x,y)=>JSON.stringify(x)===JSON.stringify(y);
const WIDTH=32;
function variants(ops,count){
  const views=[ops];
  for(let i=0;i<ops.length;i++)if(ops[i].split){
    const [a,b,h]=ops[i].split;
    for(const style of [0,1])for(let j=1;j<=count;j++)for(const sign of [-1,1]){
      const d=.48*j*sign/count,c=Math.cos(d),s=Math.sin(d);
      const split=style?[a*c-b*s,b*c+a*s,h]:[a,b,h+d];
      const y=ops.slice(); y[i]={...y[i],split}; views.push(y);
    }
  }
  return views;
}
function visible(ops,X){
  check(X.length===56,'visible');
  const coarse=variants(ops,1),fine=variants(ops,6);
  const pool=prepare(ops,X);
  function render(i,p){const t=pool.graph[i],v=new Float64Array(56);
    for(let j=0;j<56;j++)v[j]=exec(t,X[j],p);
    return v;
  }
  const coarseV=coarse.map((p,j)=>j===0?pool.v:pool.graph.map((_,i)=>render(i,p)));
  function screen(id,y){
    const score=pool.graph.map((_,i)=>{
      let s=Infinity;
      for(const v of coarseV)s=Math.min(s,fit(v[i],id,y)[0]);
      return s;
    });
    return seq(score.length).sort((a,b)=>score[a]-score[b]).slice(0,WIDTH);
  }
  function expand(idx){
    return idx.flatMap(i=>fine.map((p,j)=>({i,j,tree:pool.graph[i],ops:p,v:render(i,p)})));
  }
  return {screen,expand,C:coarse.length*pool.graph.length,F:fine.length*WIDTH,group:fine.length};
}
function observe(set,id,y,group,diagnose){
  const n=id.length,N=set.length;
  const chosen=new Set(id),free=seq(48,i=>i+8).filter(i=>!chosen.has(i));
  const fits=set.map(p=>fit(p.v,id,y));
  const err=fits.map(f=>f[0]),min=Math.min(...err);
  const temp=Math.max(.005,1.6*min/(n-2));
  const w=err.map((q,i)=>Math.exp((min-q)/temp)*(set[i].j===0?Math.max(1,(group-1)/4):1));
  const mass=sum(w),mu=new Float64Array(56),sq=new Float64Array(56);
  const P=set.map(({v},i)=>{
    const [,a,b]=fits[i],p=new Float64Array(56);
    w[i]/=mass;
    for(const q of free){const t=a*v[q]+b;p[q]=t;mu[q]+=w[i]*t;sq[q]+=w[i]*t*t;}
    return p;
  });
  const risk=P.map((p,i)=>{
    let s=0;for(const q of free)s+=(p[q]-mu[q])**2;
    return s/free.length;
  });
  const cost=risk.map((x,i)=>x+err[i]/n),best=argmin(cost);
  const q=free[argmax(free.map(i=>sq[i]-mu[i]*mu[i]))];
  const out={best,ask:{q:q-8,pred:P[best][q],alternative:mu[q],variance:sq[q]-mu[q]**2}};
  if(!diagnose)return out;
  const stats=seq(N/group,g=>{
    const e=err.slice(g*group,(g+1)*group),a=w.slice(g*group,(g+1)*group);
    return [Math.min(...e)/n,avg(e)/n,sum(a),sum(a.map(t=>t*t))/(sum(a)**2+1e-15)];
  });
  const bar=avg(y);
  out.cost=cost;
  out.x=set.map(({v,j},i)=>{
    const [,a,b]=fits[i],z=id.map(t=>v[t]),u=avg(z),den=.03+sum(z.map(t=>(t-u)**2));
    const h=z.map(t=>1/n+(t-u)**2/den),e=z.map((t,l)=>(a*t+b-y[l])**2);
    const loo=e.map((t,l)=>t/Math.max(.00001,1-h[l])**2);
    const width=free.map(q=>(P[i][q]-bar)**2);
    const g=stats[Math.floor(i/group)];
    return [cost[i],err[i]/n,risk[i],avg(e),avg(e.slice(0,8)),avg(e.slice(8)),e[n-1],
      Math.max(...e),avg(loo),Math.max(...loo),avg(loo.slice(8)),Math.max(...h),
      Math.abs(a),Math.abs(b),Math.abs(Math.abs(a)-1),den/n,avg(width),Math.max(...width),w[i],
      ...g,j===0?0:1,(err[i]-min)/n].map(t=>Math.log(t+1e-6));
  });
  return out;
}
// Train only on completed practice episodes. Each candidate gets an independent
// refit and a loss on the same future rows. No query information enters observe.
function label(set,o,X,y,paid){
  return {x:o.x,base:o.best,loss:set.map(p=>judge(p,X,y,paid)[0])};
}
// Regress within-task differences. No test feedback, absolute task difficulty,
// hypothesis id, operation weights, inputs, or learner identity are features.
function train(data,mode='contrast'){
  const d=data[0].x[0].length;
  const G=seq(d,i=>seq(d,j=>0)),B=seq(d,()=>0);
  for(const {x,base,loss} of data){
    const best=argmin(loss);
    const order=seq(x.length).sort((a,b)=>x[a][0]-x[b][0]);
    const selected=mode==='contrast'?order.slice(0,48).concat(order.filter((_,j)=>j%32===0)):order;
    const y=loss.map(t=>Math.log(t+.001));
    for(const i of selected)for(const b of [base,best]){
      const u=x[i].map((t,j)=>t-x[b][j]),z=y[i]-y[b];
      for(let a=0;a<d;a++){
        B[a]+=u[a]*z;
        for(let j=0;j<d;j++)G[a][j]+=u[a]*u[j];
      }
    }
  }
  for(let a=0;a<d;a++)G[a][a]+=.02*G[a][a]+data.length;
  return solve(G,B);
}
function pick(o,model){
  if(model==='loo')return argmin(o.x.map(x=>x[8]));
  return model?argmin(o.x.map(x=>dot(x,model))):o.best;
}

// Coarse choices are reopened on the fourth reply, with one optional incumbent.
function start(pool,prefix,buy,schedule=null){
  const id=seq(8),y=prefix.slice(),trail=[];
  check(y.length===8,'prefix');
  const seed=pool.screen(id,y),set=pool.expand(seed);
  let early,before;
  for(let k=0;k<4;k++){
    const o=observe(set,id,y,pool.group,k===3);
    if(k===0)early=set[o.best];
    if(k===3)before=o;
    const q=schedule?schedule[k]:o.ask.q;
    check(Number.isInteger(q)&&q>=0&&q<48&&!id.includes(8+q),'purchase');
    const reply=buy(q);
    trail.push({...o.ask,q,reply});id.push(q+8);y.push(reply);
  }
  return {id,y,trail,early,set,before,seed,next:pool.screen(id,y)};
}
function finish(pool,state,retain,cache){
  const {set,before,id,y,seed,next}=state,keep=(retain==='hold'?seed:next).slice();
  if(retain!=='hold'&&retain!=='erase'){
    const survivor=set[pick(before,retain)].i;
    if(!keep.includes(survivor))keep[keep.length-1]=survivor;
  }
  const key=keep.join(',');
  if(cache.has(key))return cache.get(key);
  const list=retain==='hold'?set:pool.expand(keep);
  const result={list,o:observe(list,id,y,pool.group,true)};
  cache.set(key,result);
  return result;
}
function game(i,j,h,foreign){
  const r=rnd(139700+2039*i+41*j);
  const mode=['same','translated','rotated'][(i+j)%3];
  const law=R.transform(h.env.law,r,mode);
  const p=pair(i,j,law);
  if(foreign){
    const rest=shuffled(5,r).filter(k=>!p.cols.includes(k));
    const [b,c,d]=rest,role=j%2,alpha=(r()<.5?-1:1)*(.7+.7*r()),offset=r()-.5;
    const noise=p.X.map(()=>.03*normal(r));
    p.Y=p.cols.map(col=>{
      const t=[role,[1-role,[role,col,b],c],d];
      return p.X.map((x,k)=>alpha*exec(t,x,law)+offset+noise[k]);
    });
  }
  check(equal(p.Y[0].slice(0,8),p.Y[1].slice(0,8)),'twins');
  return {...p,mode};
}
function panel(i,models=null,foreign=false){
  const h=R.histories(i),rows=[],data=[],counts={surfaces:h.tries,practice:256,paid:0,screenAndFine:0,refits:0};
  for(const j of [0,1]){
    const {X,Y,mode,offers}=game(i,j,h,foreign);
    const pool=visible(h.ops,X.slice(0,56));
    let first;
    for(let k=0;k<2;k++){
      const y=Y[k],s=start(pool,y.slice(0,8),q=>y[q+8]);
      const ids=s.id.slice(8).map(q=>q-8),cache=new Map();
      counts.paid+=ids.length;
      if(k===0)first=s.trail[0];else check(near(first.pred,s.trail[0].pred)&&first.q===ids[0],'leak');
      if(!models){
        const a=finish(pool,s,null,cache);
        data.push(label(s.set,s.before,X,y,ids.slice(0,3)),label(a.list,a.o,X,y,ids));
        counts.refits+=2*pool.F;
        counts.screenAndFine+=2*pool.C+5*pool.F;
        continue;
      }
      const loss={},idx={};
      const score=(name,p,paid=ids)=>{
        loss[name]=judge(p,X,y,paid)[0];idx[name]=[p.i,p.j];counts.refits++;
      };
      score('initial',s.early,[]);score('locked',s.early);
      let minimum=Infinity;
      for(const [name,[keep,deploy]] of Object.entries(models)){
        const a=finish(pool,s,keep,cache);
        const winner=a.list[pick(a.o,deploy)];
        score(name,winner);
        if(name==='fixed'){
          const values=label(a.list,a.o,X,y,ids).loss;
          minimum=Math.min(...values);counts.refits+=values.length;
        }
      }
      counts.screenAndFine+=2*pool.C+(4+cache.size)*pool.F;
      rows.push({i,j,k,foreign,mode,ids,informative:ids.filter(q=>offers.includes(q)).length,
        loss,idx,minimum,updates:s.trail.map(t=>[t.pred,t.alternative,t.variance,t.reply]),
        perArmFits:2*pool.C+5*pool.F,holdFits:pool.C+5*pool.F});
    }
  }
  return models?{i,rows,counts}:{i,data,counts};
}
function trainBlock(indices){
  const tasks=indices.map(i=>panel(i));
  const samples=tasks.flatMap(t=>t.data);
  return {w:train(samples),all:train(samples,'all'),indices,counts:tasks.map(t=>t.counts)};
}
function arms(m){
  return {fixed:[null,null],restart:['erase',null],hold:['hold',null],loo:[null,'loo'],
    retain:[m.w,null],rank:[null,m.w],both:[m.w,m.w],wide:[m.all,m.all]};
}
module.exports={trainBlock,panel,arms,train,interval,visible,start,finish,pick,game,observe};

function summarize(blocks,reference='both'){
  const X=blocks.flatMap(b=>b.rows);
  check(X.length===4*blocks.length&&new Set(blocks.map(b=>b.i)).size===blocks.length,'blocks');
  const out={};
  for(const name of Object.keys(X[0].loss)){
    const a=blocks.map(b=>avg(b.rows.map(t=>t.loss[name]-t.loss[reference])));
    out[name]={mse:avg(X.map(t=>t.loss[name])),delta:interval(a),
      changed:sum(X.map(t=>+(!equal(t.idx[name],t.idx[reference])))),win:sum(a.map(t=>+(t>0)))};
  }
  out.bestInFixed=avg(X.map(t=>t.minimum));
  out.initialMiss=sum(X.map(t=>+(t.informative===0)));
  return out;
}
function audit(m,blocks){
  check(equal(m.indices,seq(16,i=>i+300)),'training');
  check(blocks.length===24,'size');
  for(const [j,b] of blocks.entries()){
    check(b.i===500+j,'key');
    for(const [r,t] of b.rows.entries()){
      check(t.i===b.i&&t.j===Math.floor(r/2)&&t.k===r%2&&t.foreign===(b.i%2===1),'unit');
      check(t.ids.length===4&&new Set(t.ids).size===4&&t.ids.every(q=>Number.isInteger(q)&&q>=0&&q<48),'price');
      check(Object.keys(t.loss).length===10&&Object.values(t.loss).every(q=>Number.isFinite(q)&&q>=0),'loss');
      check(t.minimum<=t.loss.fixed+1e-10&&t.minimum<=t.loss.rank+1e-10,'oracle');
      if(equal(t.idx.fixed,t.idx.retain))check(near(t.loss.fixed,t.loss.retain),'identical');
      if(!t.k){
        const peer=b.rows[r+1];
        check(equal(t.idx.initial,peer.idx.initial)&&t.ids[0]===peer.ids[0]&&equal(t.updates[0].slice(0,3),peer.updates[0].slice(0,3)),'prefix');
      }
    }
  }
  const total=bs=>Object.fromEntries(Object.keys(bs[0]).map(k=>[k,sum(bs.map(q=>q[k]))]));
  return {practice:total(m.counts),evaluation:total(blocks.map(b=>b.counts)),all:summarize(blocks),
    original:summarize(blocks.filter(b=>b.i%2===0)),deep:summarize(blocks.filter(b=>b.i%2===1))};
}
module.exports.audit=audit;
if(require.main===module){
  const fs=require('node:fs'),[mode,...args]=process.argv.slice(2);
  const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
  if(mode==='practice') console.log(JSON.stringify(trainBlock(seq(16,i=>300+i))));
  else if(mode==='evaluate'){
    const models=arms(read(args.shift()));
    for(const n of args)console.log(JSON.stringify(panel(+n,models,+n%2===1)));
  }else if(mode==='audit'){
    const m=read(args.shift());
    const blocks=args.flatMap(f=>fs.readFileSync(f,'utf8').trim().split('\n').map(JSON.parse));
    console.log(JSON.stringify(audit(m,blocks),null,2));
  }else throw Error('practice | evaluate MODEL IDS... | audit MODEL FILES...');
}
