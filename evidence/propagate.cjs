'use strict';
// Propagate calibration uncertainty through the executable before committing to a graph.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),A=require('./alternatives.cjs'),S=require('./suspect.cjs'),
 U=require('./transit.cjs'),J=require('./probe.cjs');
const {ar}=T,graph=U.graph,G=graph.length,N=81*G,delay=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));

function proposals(memory,trace,turn=false){
 let models=J.prior(memory,'adapt');
 for(const t of trace)models=J.posterior(models,J.features(...J.grid[t.id]),t.y);
 const center=J.center(models),r=P.rng(786253);
 // Same random stream across all recipients. Stratify mixture assignment and
 // pair opposite draws. Rotation preserves each perturbation norm.
 const norm=()=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
 const draws=[];
 for(let i=0;i<12;i++){
   let n=0,t=(i+.5)/12;
   while(n+1<models.length&&t>models[n].w)t-=models[n++].w;
   const {m,C}=models[n],L=ar(10,()=>ar(10,()=>0));
   for(let j=0;j<10;j++)for(let k=0;k<=j;k++){
      let a=C[j][k];for(let z=0;z<k;z++)a-=L[j][z]*L[k][z];
      L[j][k]=k===j?Math.sqrt(Math.max(0,a)):L[k][k]?a/L[k][k]:0;
   }
   const p=ar(10,norm);
   for(const sign of [1,-1]){
     const d=m.map((x,j)=>x-center[j]+sign*L[j].reduce((s,v,k)=>s+v*p[k],0));
     if(turn)for(let j=0;j<3;j++)[d[j],d[j+3]]=[d[j+3],d[j]];
     draws.push({left:center.map((x,j)=>x+d[j])});
   }
 }
 return draws;
}
// Select a bounded number of leading candidates by point likelihood times
// prior mass, or by point likelihood alone for settled rows.
function top(w,k){
 const h=[];
 for(let i=0;i<w.length;i++){
   if(h.length<k){
     let j=h.length;
     while(j&&w[i]<w[h[(j-1)>>1]]){h[j]=h[(j-1)>>1];j=(j-1)>>1}
     h[j]=i;
   }else if(w[i]>w[h[0]]){
     let j=0;
     while(2*j+1<k){
       let b=2*j+1;if(b+1<k&&w[h[b+1]]<w[h[b]])b++;
       if(w[h[b]]>=w[i])break;
       h[j]=h[b];j=b;
     }
     h[j]=i;
   }
 }
 return h;
}
function integrate(fit,inputs,y,params,gate,mass){
 const {log,m,best}=fit;
 const w=m===G?log:log.map((x,j)=>x*mass[j]);
 const mu=P.avg(y),ss=y.reduce((s,v)=>s+(v-mu)**2,0),n=y.length;
 const ys=y.map(v=>v-mu),out=log.slice();
 for(const j of top(w,192)){
   const t=T.bind(graph[j%G],delay[Math.floor(j/G)]);
   let sum=0;
   for(const z of params){
     const ops=[z,gate];let a=0,b=0,c=0;
     for(let k=0;k<n;k++){
       const u=S.value(t,ops,inputs[k]);a+=u;b+=u*u;c+=u*ys[k];
     }
     const v=Math.max(0,b-a*a/n);
     const l=-.5*Math.log1p(v/.002)-.5*(n+3)*Math.log(.006+Math.max(0,ss-c*c/(v+.002)));
     sum+=Math.exp(l-best);
   }
   out[j]=sum/params.length;
 }
 return out;
}
function compiler(p,ops){
  const X=p.X.concat(p.offers),cols=new Map(),fits=new Map();
  function column(i){
    if(cols.has(i))return cols.get(i);
    const out=new Float64Array(i<8?G:N),seen=new Map();
    for(let h=0;h<(i<8?1:81);h++){
      const x=delay[h].map((l,j)=>X[i][4*l+j]),s=x.join(',');
      if(seen.has(s)){const j=seen.get(s);out.set(out.subarray(j,j+G),h*G);continue}
      seen.set(s,h*G);
      for(let g=0;g<G;g++)out[h*G+g]=S.value(graph[g],ops,x);
    }
    cols.set(i,out);return out;
  }
  function fit(ids,y){
    const key=ids.join(':');
    if(fits.has(key))return fits.get(key);
    const n=y.length,m=n===8?G:N,Z=ids.map(column),u=P.avg(y),ss=y.reduce((s,v)=>s+(v-u)**2,0);
    const a=new Float64Array(m),b=new Float64Array(m),log=new Float64Array(m);
    let best=-Infinity;
    for(let j=0;j<m;j++){
      let s=0,q=0,r=0;
      for(let k=0;k<n;k++){
        const z=Z[k][k<8?j%G:j];s+=z;q+=z*z;r+=z*(y[k]-u);
      }
      const v=Math.max(0,q-s*s/n);a[j]=r/(v+.002);b[j]=u-a[j]*s/n;
      log[j]=-.5*Math.log1p(v/.002)-.5*(n+3)*Math.log(.006+Math.max(0,ss-a[j]*r));
      best=Math.max(best,log[j]);
    }
    for(let j=0;j<m;j++)log[j]=Math.exp(log[j]-best);
    const fit={a,b,log,m,best};fits.set(key,fit);return fit;
  }
  function solve(mem,params=null,forced=null){
    const ids=ar(8),y=p.y.slice(),free=ar(24),trace=[],trees=[],states=[];
    function next(ask){
      const f=fit(ids,y),{a,b,m}=f,w=new Float64Array(N);
      const log=params==='soft'?f.log.map(x=>x**.65):params?integrate(f,ids.map(i=>X[i]),y,params,ops[1],mem.mass):f.log;
      let total=0,best=0,cold=0;
      for(let j=0;j<N;j++){cold+=log[j%m];total+=w[j]=log[j%m]*mem.mass[j];best=Math.max(best,w[j])}
      function draw(k){
        let j=0,s=0;return ar(k,i=>{
          const target=total*(i+.5)/k;while(j+1<N&&s+w[j]<target)s+=w[j++];
          return {tree:T.bind(graph[j%G],delay[Math.floor(j/G)]),ops,j};
        });
      }
      const reps=draw(16),samples=draw(64);
      trees.push(A.choose(reps,ids.map(i=>X[i]),y,p.offers).tree);
      if(!ask)return;
      const state={peak:best/total,forecast:k=>samples.map(({tree,j})=>a[j%m]*S.value(tree,ops,p.offers[k])+b[j%m])};
      const choices=T.rank(state,free),c=forced?choices.find(v=>v.id===forced[trace.length]):T.pick(choices,'info');
      const z=ask(c.id);trace.push([c.id,c.mu,c.variance,z]);free.splice(free.indexOf(c.id),1);ids.push(c.id+8);y.push(z);
    }
    return ask=>{for(let i=0;i<4;i++)if(next(ask))return {trace,trees,states};next(null);return {trace,trees,states}};
  }
  return {solve,count:()=>fits.size};
}
module.exports={proposals,top,compiler};
