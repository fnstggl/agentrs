'use strict';
// Belief over two kinds of programs, plus the possibility of no transfer.
// The only callback with access to new measurements is ask.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),A=require('./alternatives.cjs'),S=require('./suspect.cjs'),
 U=require('./transit.cjs'),C=require('./compress.cjs'),D=require('./moment_trial.cjs');
const {ar}=T,graph=U.graph,G=graph.length,N=81*G,delay=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));
function remember(trees){
 const data=U.read(trees),full=C.compact(data),simple=U.search(data,'perm');
 const flex=U.distribution(full.models),perm=U.distribution(simple.models);
 const logOdds=full.evidence-simple.evidence,prob=1/(1+Math.exp(-logOdds));
 const mass=flex.mass.map((x,j)=>prob*x+(1-prob)*perm.mass[j]);
 return {mix:{mass,prob},flex,perm,empty:{mass:new Float64Array(N).fill(1)},
   summary:{prob,logOdds,reads:full.reads,leaves:full.leaves,low:full.best,lowSimple:simple.low}};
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
    const fit={a,b,log,m};fits.set(key,fit);return fit;
  }
  function solve(mem,stop=()=>false,forced=null){
    const ids=ar(8),y=p.y.slice(),free=ar(24),trace=[],trees=[],states=[];
    function next(ask){
      const {a,b,log,m}=fit(ids,y),w=new Float64Array(N);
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
      const q={tree:trees.at(-1),ops},fitX=ids.map(i=>X[i]);
      const train=D.deploy(q,fitX,y,fitX),error=P.avg(train.map((x,j)=>(x-y[j])**2));
      const last=trace.at(-1),surprise=last?(last[3]-last[1])**2/(.002+last[2]):0;
      const signals=[trace.length,best/total,c.info,c.variance,c.similar,
        P.avg(choices.map(x=>x.variance)),Math.log(total/cold),mem.prob??0,error,surprise];
      // Evaluate the committed graph where its competitors predict
      // different outcomes. The new inputs contain no measured responses.
      const cloud=(X,n=64)=>{
        const u=P.rng(119907);
        return ar(n,()=>ar(X[0].length,j=>X[Math.floor(u()*X.length)][j]));
      };
      const future=cloud(p.offers),target=D.deploy(q,fitX,y,future);
      function risk(weight){
        const sum=weight.reduce((a,b)=>a+b,0);
        let j=0,used=0,s=0;
        for(let k=0;k<64;k++){
          const at=(k+.5)*sum/64;
          while(j+1<N&&used+weight[j]<at)used+=weight[j++];
          const proposed={tree:T.bind(graph[j%G],delay[Math.floor(j/G)]),ops};
          const prediction=D.deploy(proposed,fitX,y,future);
          for(let t=0;t<future.length;t++)s+=(target[t]-prediction[t])**2;
        }
        return s/(64*future.length);
      }
      const posterior=risk(w);
      const skeptical=risk(w.map((_,j)=>log[j%m]*(1+(mem.mass[j]-1)*.5/.85)));
      const robust=risk(w.map((_,j)=>Math.pow(log[j%m],.65)*(1+(mem.mass[j]-1)*.5/.85)));
      signals.push(posterior,skeptical,robust);
      states.push(signals);
      if(stop(signals))return true;
      const z=ask(c.id);trace.push([c.id,c.mu,c.variance,z]);free.splice(free.indexOf(c.id),1);ids.push(c.id+8);y.push(z);
    }
    return ask=>{for(let i=0;i<4;i++)if(next(ask))return {trace,trees,states};next(null);return {trace,trees,states}};
  }
  return {solve,count:()=>fits.size};
}
module.exports={remember,compiler};
