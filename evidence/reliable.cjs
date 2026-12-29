'use strict';
// All hypotheses share the component estimates. Only revealed responses
// enter the score. The proposal integrates out an unknown output scale.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),A=require('./alternatives.cjs'),
 D=require('./moment_trial.cjs'),M=require('./moment.cjs'),B=require('./agreement.cjs'),R=require('./revision.cjs');
const {ar}=T,avg=P.avg;
function parts(h) {
  const q=A.recover(h.channel(1)),smooth=R.surface(h.channel(0).rows).p;
  if(!q.C)return {repair:[smooth,q.model],trim:[smooth,q.model]};
  const [u,v,b]=q.base.split;
  const kept=q.rows.filter(([x,y])=>Math.abs(u*x+v*y-b-M.phi(v*x-u*y).reduce((s,a,j)=>s+a*q.m[j],0))>.04);
  return {repair:[smooth,B.refine(q.model,q.rows,q.base)],trim:[smooth,M.fit(kept,q.base,q.m)]};
}
const graph=P.language([],4).graph,G=graph.length,lags=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3)),N=G*81;
function execute(t,ops,x) {
  if(typeof t==='number')return x[t];
  return D.evalNode(ops[t[0]],execute(t[1],ops,x),execute(t[2],ops,x));
}
// Each candidate has one value on a settled row regardless of time binding.
function build(ops,p){
  const saved=new Map();
  const X=p.X.concat(p.offers),cache=new Map();
  function col(i){
    if(cache.has(i))return cache.get(i);
    const z=new Float64Array(i<8?G:N),v=X[i],done=new Map();
    const H=i<8?1:81;
    for(let j=0;j<H;j++){
      const x=lags[j].map((s,b)=>v[4*s+b]),key=x.join(',');
      if(done.has(key)){const pos=done.get(key);z.set(z.subarray(pos,pos+G),j*G);continue}
      done.set(key,j*G);
      for(let g=0;g<G;g++)z[j*G+g]=execute(graph[g],ops,x);
    }
    cache.set(i,z);return z;
  }
  const bound=j=>T.bind(graph[j%G],lags[Math.floor(j/G)]);
  function features(idx,y,j,a,b,rss,varx){
    const t=bound(j),w=idx.map(i=>col(i)[i<8?j%G:j]),u=avg(w),n=y.length;
    // Standardized out-of-fold errors. A high leverage row can appear to fit
    // even if its prediction from all other observations would have failed.
    let max=0,tail=0,cost=0,late=0,near=0,relief=0,conflict=0;
    for(let k=0;k<n;k++){
      const err=y[k]-a*w[k]-b,h=1/n+(w[k]-u)**2/(varx+.002);
      const loo=err/Math.max(.015,1-h);
      const influence=Math.log1p((loo/.06)**2);
      max=Math.max(max,influence);cost+=influence;tail+=Math.min(4,influence);
      if(k>=8)late+=influence;
      const x=X[idx[k]],flips=[];
      function path(v){
        if(typeof v==='number')return x[v];
        const l=path(v[1]),r=path(v[2]),m=ops[v[0]];
        if(m.split){
          const [nx,ny,c]=m.split;
          const d=nx*l+ny*r-c-(m.m?M.phi(ny*l-nx*r).reduce((s,z,i)=>s+z*m.m[i],0):0);
          flips.push([v,Math.abs(d),D.evalNode({left:d>0?m.left:m.right},l,r)]);
        }
        return D.evalNode(m,l,r);
      }
      path(t);
      function changed(v,target,replacement){
        if(typeof v==='number')return x[v];
        if(v===target)return replacement;
        return D.evalNode(ops[v[0]],changed(v[1],target,replacement),changed(v[2],target,replacement));
      }
      let risk=0,help=0;
      const looA=a-(w[k]-u)*loo/(varx+.002);
      for(const [node,margin,replacement] of flips){
        if(margin>.3)continue;
        const trust=Math.exp(-margin/.05);
        const residual=loo-looA*(changed(t,node,replacement)-w[k]);
        risk=Math.max(risk,trust);
        help=Math.max(help,trust*(influence-Math.log1p((residual/.06)**2)));
      }
      relief+=help;near+=risk;conflict+=risk*influence;
    }
    const m=Math.abs(a);
    return [Math.min(4,m),Math.min(4,Math.abs(b)),Math.min(5,(m-1)**2),
      Math.log(varx+.03),Math.log1p(rss/.006),max,cost/n,tail/n,late/Math.max(1,n-8),
      near/n,conflict/n,relief,Math.min(1,relief)];
  }
  function propose(idx,y,classic=false,power=1){
    const n=y.length,C=idx.map(col),u=avg(y),ss=y.reduce((s,v)=>s+(v-u)**2,0);
    const L=n===8?G:N,V=new Float64Array(L),slope=new Float64Array(L),
      bias=new Float64Array(L),err=new Float64Array(L),log=new Float64Array(L);
    const lambda=classic===true ? .03 : .002;
    let best=Infinity;
    for(let j=0;j<L;j++){
      let s=0,q=0,r=0;
      const g=j%G;
      for(let k=0;k<n;k++){const z=C[k][idx[k]<8?g:j];s+=z;q+=z*z;r+=z*(y[k]-u)}
      const variance=V[j]=Math.max(0,q-s*s/n);
      const a=slope[j]=r/(variance+lambda);bias[j]=u-a*s/n;
      err[j]=Math.max(0,ss-a*r);best=Math.min(best,err[j]);
    }
    let total=0;
    for(let j=0;j<L;j++){
      const logit=classic?-(err[j]-best)/Math.max(.005,1.6*best/(n-2)):
        -.5*Math.log(1+V[j]/lambda)-.5*(n+3)*Math.log((err[j]+.006)/(best+.006));
      total+=log[j]=Math.exp(power*logit);
    }
    let z=0,pos=0;const memo=new Map();
    const draws=ar(128,i=>{
      const goal=(i+.5)/128*(L===G?81:1)*total;
      while(pos+1<N&&z+log[pos%L]<goal){z+=log[pos%L];pos++}
      const j=pos%L;
      if(!memo.has(j))memo.set(j,features(idx,y,pos,slope[j],bias[j],err[j],V[j]));
      return {j:pos,a:slope[j],b:bias[j],f:[...memo.get(j),Math.log(log[j])/power]};
    });
    return draws;
  }
  const value=(q,i)=>q.a*execute(bound(q.j),ops,X[i])+q.b;
  const read=(weights,classic=false,power=1)=>(idx,y)=>{
    const key=JSON.stringify([idx,y,classic,power]);
    if(!saved.has(key))saved.set(key,propose(idx,y,classic,power));
    const d=saved.get(key),w=prob(d,weights);
    let j=0,s=w[0];
    function picks(k){
      j=0;s=w[0];return ar(k,i=>{while(s<(i+.5)/k&&j+1<w.length)s+=w[++j];return d[j]});
    }
    const draws=picks(64);
    const programs=picks(16).map(q=>({tree:bound(q.j),ops}));
    return {forecast:i=>draws.map(q=>value(q,i+8)),peak:Math.max(...w),programs};
  };
  return {propose,value,read};
}
function prob(draws,w){
  const z=draws.map(d=>w.reduce((s,v,i)=>s+v*d.f[i],0)),m=Math.max(...z);
  const p=z.map(v=>Math.exp(v-m)),s=p.reduce((a,b)=>a+b,0);
  return p.map(x=>x/s);
}
module.exports={build,parts,prob};
