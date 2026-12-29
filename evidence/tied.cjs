// Experimental branch of the graph learner. No access to Python or hidden state.
// This module is also usable as CommonJS in Node. The public input is eight
// (input, response) pairs and 48 possible actions. buy(i) is the only query.
"use strict";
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
// Fit smooth and oblique split surfaces to measured component responses.
// No gate normal, transfer coefficients or target wiring are provided.
function learn(rows,num=128) {
  function train(split,n) {
    const x=[[],[]],y=[[],[]];
    for(let j=0;j<n;j++){
      const [a,b,t]=rows[j],k=split && a*split[0]+b*split[1]>split[2]?1:0;
      x[k].push(basis(a,b));y[k].push(t);
    }
    if(split && Math.min(...x.map(z=>z.length))<15)return null;
    return {split,left:ridge(x[0],y[0],.025),right:split?ridge(x[1],y[1],.025):null};
  }
  const n=Math.floor(num*.75);
  let winner,best=Infinity;
  for(let j=-1;j<180;j++){
    const phase=Math.floor(j/5)*Math.PI/36;
    const p=train(j<0?null:[Math.cos(phase),Math.sin(phase),.1*(j%5-2)],n);
    if(!p)continue;
    const e=mean(rows.slice(n,num).map(([a,b,y])=>(op(p,a,b)-y)**2));
    if(e<best){winner=p;best=e;}
  }
  return train(winner.split,num);
}
function execute(t,x,ops){
  if(typeof t==="number")return x[t];
  return op(ops[t[0]],execute(t[1],x,ops),execute(t[2],x,ops));
}
function trees(d) {
  const out=[];
  function more(v){
    const [a,b,c,e]=v;
    for(let i=0;i<2;i++){
      if(v.length===2)out.push([i,a,b]);
      for(let j=0;j<2;j++){
        if(v.length===3)out.push([i,[j,a,b],c]);
        if(v.length===4)for(let k=0;k<2;k++)
          out.push([i,[j,a,b],[k,c,e]],[i,[j,[k,a,b],c],e]);
      }
    }
    if(v.length<4)for(let i=0;i<d;i++)if(!v.includes(i))more(v.concat(i));
  }
  more([]);
  return out;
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
function deploy(artifact,X,y,Q){
  const v=X.map(x=>execute(artifact.tree,x,artifact.ops));
  const [,a,b]=fit(v,seq(y.length),y);
  return Q.map(x=>a*execute(artifact.tree,x,artifact.ops)+b);
}
function prepare(ops,visible) {
  check(visible.length===56,'context');
  const graph=trees(visible[0].length);
  const v=graph.map(t=>Float64Array.from(visible,x=>execute(t,x,ops)));
  return {ops,graph,v};
}
function inspect(pool,id,y,prev) {
  const {graph,v}=pool,n=y.length;
  const scores=v.map(x=>fit(x,id,y));
  let j=0;for(let i=1;i<scores.length;i++)if(scores[i][0]<scores[j][0])j=i;
  const [best,a,b]=scores[j],temp=Math.max(.006,1.8*best/(n-2));
  const w=scores.map(z=>Math.exp((best-z[0])/temp)),s=sum(w);
  const mu=seq(48,()=>0),ss=mu.slice();
  for(let k=0;k<w.length;k++){
    const p=w[k]/s;
    if(p<1e-15)continue;
    const [,c,d]=scores[k];
    for(let i=0;i<48;i++){
      const u=c*v[k][8+i]+d;
      mu[i]+=p*u;ss[i]+=p*u*u;
    }
  }
  const variance=ss.map((q,i)=>id.includes(i+8)?-Infinity:Math.max(0,q-mu[i]**2));
  const row=argmax(variance),alive=seq(48).filter(i=>!id.includes(8+i));
  const pred=i=>a*v[j][i]+b;
  const resid=id.map((h,l)=>Math.abs(pred(h)-y[l]));
  const nearest=scores.map(z=>z[0]).sort((a,b)=>a-b);
  const ym=mean(y);
  const features=[n-8,variance[row],mean(alive.map(i=>variance[i])),best/n,1/s,dot(w,w)/s**2,
    nearest[7]-best,mean(alive.map(i=>(mu[i]-pred(i+8))**2)),Math.abs(a),
    Math.sqrt(sum(y.map(t=>(t-ym)**2))/(n-1)),Math.max(...resid),mean(resid),prev,
    Math.max(...alive.map(i=>Math.abs(pred(i+8)-ym)))];
  return {j,row,pred,mu,features};
}
function episode(pool,y8,buy,policy,cap=8,forced=null) {
  const {graph,ops}=pool,id=seq(8),y=y8.slice(),trail=[],programs=[];
  let prev=0;
  for(let k=0;;k++){
    const z=inspect(pool,id,y,prev);
    programs.push({tree:graph[z.j],ops});
    if(k===cap||!policy(z.features)) break;
    const q=forced?forced[k]:z.row;
    check(Number.isInteger(q)&&q>=0&&q<48&&!id.includes(q+8),'row');
    const before={q,forecast:z.pred(q+8),average:z.mu[q],variance:z.features[1]};
    const reply=buy(q);
    prev=Math.abs(reply-before.forecast);
    trail.push({...before,reply});id.push(q+8);y.push(reply);
  }
  return {programs,trail,ids:id.slice(8).map(i=>i-8),fits:programs.length*graph.length};
}
// Independent implementation of the linear buy-or-stop procedure in learn_stop.py.
// No dependencies. Float64 optimizer, MT19937 low 24 bits for the initial layer.
function linearController(histories) {
  const tr=histories.flatMap(h=>h.rows);
  const logFeatures=x=>x.map(v=>Math.log(Math.max(0,v)+1e-5));
  const obs=tr.flatMap(h=>h.features.map(logFeatures));
  const mean=Array.from({length:14},(_,j)=>obs.reduce((s,x)=>s+x[j],0)/obs.length);
  const sd=mean.map((v,j)=>Math.max(.1,Math.sqrt(obs.reduce((s,x)=>s+(x[j]-v)**2,0)/(obs.length-1))));
  const normal=x=>logFeatures(x).map((v,j)=>Math.min(4,Math.max(-4,(v-mean[j])/sd[j]))).concat(1);
  const X=tr.map(r=>r.features.map(normal)),Y=tr.map(r=>r.loss.map((v,j)=>v+.003*j));
  let mt=[142];
  for(let i=1;i<624;i++) mt.push((Math.imul(1812433253,mt[i-1]^(mt[i-1]>>>30))+i)>>>0);
  const w=Array.from({length:15},(_,i)=>{
    const y=(mt[i]&0x80000000)|(mt[i+1]&0x7fffffff);
    let u=mt[i+397]^(y>>>1)^((y&1)?0x9908b0df:0);
    u^=u>>>11; u^=(u<<7)&0x9d2c5680; u^=(u<<15)&0xefc60000; u^=u>>>18;
    return ((u&0xffffff)/8388608-1)/Math.sqrt(14);
  });
  const score=x=>x.reduce((s,v,j)=>s+w[j]*v,0);
  const a=w.map(()=>0),v=w.map(()=>0);
  for(let t=1;t<=160;t++) {
    const grad=w.map(q=>.00002*q);
    for(let i=0;i<X.length;i++) {
      const p=X[i].map(x=>1/(1+Math.exp(-score(x))));
      const reach=[1];
      for(const q of p) reach.push(reach.at(-1)*q);
      let tail=Y[i][8];
      for(let h=7;h>=0;h--) {
        const g=reach[h]*p[h]*(1-p[h])*(tail-Y[i][h])/X.length;
        for(let j=0;j<15;j++) grad[j]+=g*X[i][h][j];
        tail=p[h]*tail+(1-p[h])*Y[i][h];
      }
    }
    for(let j=0;j<15;j++) {
      a[j]=.9*a[j]+.1*grad[j]; v[j]=.999*v[j]+.001*grad[j]**2;
      w[j]=.999*w[j]-.02*a[j]/(1-.9**t)/(Math.sqrt(v[j]/(1-.999**t))+1e-8);
    }
  }
  return x=>score(normal(x))>0;
}

// Independent challenge worlds. The repeated column carries no side marker.
function world(i) {
  const r=rnd(5195131+3851*i);
  const coef=()=>[.08*normal(r),.65*(r()<.5?-1:1),.5*(r()<.5?-1:1),.3*normal(r),.2*normal(r),.2*normal(r),0,0,0,0];
  const angle=Math.PI*r();
  const law=[{split:null,left:coef(),right:null},
    {split:[Math.cos(angle),Math.sin(angle),.3*(r()-.5)],left:coef(),right:coef()}];
  const practice=law.map(p=>seq(128,()=>{
    const a=r()*2-1,b=r()*2-1;
    return [a,b,op(p,a,b)+.03*normal(r)];
  }));
  return {law,practice,ops:practice.map(t=>learn(t))};
}
function pair(i,j,law,shift=false){
  const seed=8498003+773*i+31*j,r=rnd(seed);
  const [a,b,c,d,e]=shuffled(5,r);
  const offers=shuffled(48,r).slice(0,8);
  const X=seq(152,k=>{
    const x=seq(5,()=>r()*2-1);
    if(k<56&&!offers.includes(k-8))x[e]=x[a];
    return x;
  });
  const alpha=(r()<.5?-1:1)*(.7+.7*r()),offset=r()-.5,noise=X.map(()=>.03*normal(r));
  const role=j%2;
  const shifted=JSON.parse(JSON.stringify(law));
  if(shift)shifted[1].split[2]+=.3*(i%2===0?1:-1);
  const Y=[a,e].map(col=>{
    const tree=[role,[1-role,col,b],[1-role,c,d]];
    return X.map((x,k)=>alpha*execute(tree,x,shifted)+offset+noise[k]);
  });
  return {seed,X,Y,cols:[a,e],offers,shifted};
}
function design(X){
  const V=X.slice(0,56).map(x=>[1,...x]),id=seq(8);
  for(let j=0;j<8;j++){
    const G=seq(6,l=>seq(6,k=>sum(id.map(i=>V[i][l]*V[i][k]))+(l===k?.01:0)));
    const q=argmax(V.map((x,i)=>id.includes(i)?-Infinity:dot(x,solve(G,x))));
    id.push(q);
  }
  return id.slice(8).map(i=>i-8);
}
function judge(p,X,y,ids){
  const id=seq(8).concat(ids.map(q=>q+8));
  const pred=deploy(p,id.map(k=>X[k]),id.map(k=>y[k]),X.slice(56));
  const truth=y.slice(56);
  const regret=mean(seq(12,i=>{
    const n=i*8;
    return Math.max(...truth.slice(n,n+8))-truth[n+argmax(pred.slice(n,n+8))];
  }));
  return [mse(pred,truth),regret];
}
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const leaves=t=>Number.isInteger(t)?[t]:[...leaves(t[1]),...leaves(t[2])];
const buyAll=()=>true;
function play(pool,y,rule,cap=8,schedule=null){
  const paid=[];
  const trace=episode(pool,y.slice(0,8),q=>{
    check(!paid.includes(q)&&paid.length<cap,'overspent');
    paid.push(q);
    return y[q+8];
  },rule,cap,schedule);
  check(equal(paid,trace.ids),'receipt');
  return trace;
}
function testPair(i,j,env,rule,shift=false){
  const {X,Y,cols,seed,offers}=pair(i,j,env.law,shift);
  const pool=prepare(env.ops,X.slice(0,56)),optimal=design(X);
  const live=Y.map(y=>play(pool,y,rule));
  const same=live.map(l=>[l.programs[0].tree,l.trail[0]?.q,l.trail[0]?.forecast,l.trail[0]?.average]);
  check(equal(same[0],same[1]),'information leak before purchase');
  const rows=Y.map((y,k)=>{
    const a=live[k],ids=a.ids,m=ids.length;
    const full=play(pool,y,buyAll),linear=play(pool,y,buyAll,8,optimal);
    const passive=play(pool,y,buyAll,8,seq(8));
    const cross=play(pool,Y[1-k],buyAll,m,ids),restore=play(pool,y,buyAll,m,ids);
    check(equal(a,restore)&&equal(full.ids.slice(0,m),ids)&&equal(a.programs,full.programs.slice(0,m+1)),'restore');
    const count=l=>l.fits;
    const initial=a.programs[0],final=a.programs[m],wrong=cross.programs[m];
    const contrast=ids.filter(q=>offers.includes(q)).length;
    if(!contrast)check(equal(final,wrong),'cross without contrast');
    const value=(l,t)=>judge(l.programs[t],X,y,l.ids.slice(0,t));
    const loss={live:value(a,m),initial:value(a,0),held:judge(initial,X,y,ids),cross:value(cross,m),
      design:value(linear,m),passive:value(passive,m),full:value(full,8),design8:value(linear,8),
      passive8:value(passive,8),active2:value(full,2),design2:value(linear,2),passive2:value(passive,2)};
    const fits=sum([a,full,linear,passive,cross,restore].map(count));
    return {i,j,k,seed,m,ids,first:full.ids[0],firstInformative:offers.includes(full.ids[0]),
      contrast,truth:cols[k],other:cols[1-k],correct:leaves(final.tree).includes(cols[k])&&!leaves(final.tree).includes(cols[1-k]),
      edited:!equal(initial,final),initial:initial.tree,final:final.tree,cross:wrong.tree,
      loss,liveFits:a.fits,fits,trail:a.trail,design:optimal};
  });
  return rows;
}
function panel(i,rule,shift=false){
  const env=world(i);
  return seq(4,j=>testPair(i,j,env,rule,shift)).flat();
}
function interval(x){
  const r=rnd(233);
  const d=seq(5000,()=>mean(x.map(()=>x[Math.floor(r()*x.length)]))).sort((a,b)=>a-b);
  return [mean(x),d[125],d[4874]];
}
function stats(data){
  const flat=data.flat();
  const total=f=>sum(flat.map(f));
  const out={n:flat.length,buys:total(q=>q.m),first:total(q=>+(q.k===0&&q.firstInformative)),
    missed:total(q=>+(q.contrast===0)),correct:total(q=>+q.correct),edits:total(q=>+q.edited),
    fits:total(q=>q.fits),liveFits:total(q=>q.liveFits),hist:seq(9,i=>total(q=>+(q.m===i)))};
  for(const a of Object.keys(flat[0].loss)){
    const ref=a.endsWith('2')?'active2':a.endsWith('8')?'full':'live';
    const delta=k=>interval(data.map(block=>mean(block.map(q=>q.loss[a][k]-q.loss[ref][k]))));
    out[a]={mse:mean(flat.map(q=>q.loss[a][0])),regret:mean(flat.map(q=>q.loss[a][1])),
      ref,mseDelta:delta(0),regretDelta:delta(1)};
  }
  return out;
}

function verify(train,ev) {
  check(train.length===6&&ev.length===12,'histories');
  const rule=linearController(train),rows=ev.flatMap(d=>d.rows);
  const stops=rows.map(q=>{let k=0;while(k<8&&rule(q.features[k]))k++;return k;});
  const error=mean(rows.map((q,i)=>q.loss[stops[i]]));
  check(sum(stops)===172&&Math.abs(error-.00539073)<1e-9,'linear parity');
  check(trees(5).length===2200,'grammar');
  const z=world(900),p=pair(900,0,z.law);
  check(equal(p.Y[0].slice(0,8),p.Y[1].slice(0,8)),'prefix');
  check(p.Y[0].slice(8,56).every((v,i)=>p.offers.includes(i)||v===p.Y[1][8+i]),'offers');
  const pool=prepare(z.ops,p.X.slice(0,56));
  check(episode(pool,p.Y[0].slice(0,8),()=>{throw Error('unpaid')},()=>false).ids.length===0,'stop');
  let blocked=false;
  try{play(pool,p.Y[0],buyAll,2,[1,1]);}catch(e){blocked=e.message==='row';}
  check(blocked,'repeat');
  return {archivedMSE:error,purchases:sum(stops),fitsPerStep:pool.graph.length};
}
function runFiles(read,write){
  const readSet=n=>seq(6,i=>read('stop_'+n+'_'+i+'.jsonl').trim().split('\n').map(JSON.parse)).flat();
  const train=readSet('train'),ev=readSet('eval');
  const result={checks:verify(train,ev)},rule=linearController(train);
  for(const name of ['tied','shifted']){
    const data=seq(12,i=>panel(i,rule,name==='shifted'));
    result[name]=stats(data);
    for(let j=0;j<4;j++)write(name+j+'.jsonl',data.slice(j*3,j*3+3).map(b=>JSON.stringify(b)).join('\n')+'\n');
  }
  write('tied_summary.json',JSON.stringify(result,null,2)+'\n');
}
if(typeof module!=='undefined'){
  module.exports={linearController,prepare,episode,deploy,play,world,pair,judge,design,verify,stats,panel};
  if(require.main===module){
    const fs=require('node:fs');
    runFiles(name=>fs.readFileSync(__dirname+'/'+name,'utf8'),(name,s)=>fs.writeFileSync(name,s,{flag:'wx'}));
  }
}
