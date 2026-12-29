'use strict';
// Match the existing ordinary scorer but expose the evidence normalizers
// for two competing models of the relation to the preceding eight tasks.
const B=require('./paths.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),S=require('./suspect.cjs'),
 A=require('./alternatives.cjs'),D=require('./moment_trial.cjs');
const {ar}=T,graph=P.language([],4).graph,G=graph.length,N=81*G;
const delay=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));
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
  function solve(mem,policy,buy,forced=null,collect=null){
    const ids=ar(8),y=p.y.slice(),free=ar(24),trace=[],trees=[],decisions=[];
    function step(t){
      const {a,b,log,m}=fit(ids,y);
      function posterior(alpha){
        const w=new Float64Array(N);let total=0,peak=0;
        for(let j=0;j<N;j++){
          const mass=1+alpha*(mem.mass[j]-1);
          total+=w[j]=mass*log[j%m];peak=Math.max(peak,w[j]);
        }
        function draw(k){
          let j=0,s=0;return ar(k,i=>{
            const target=total*(i+.5)/k;while(j+1<N&&s+w[j]<target)s+=w[j++];
            return {tree:T.bind(graph[j%G],delay[Math.floor(j/G)]),ops,j};
          });
        }
        const reps=draw(16),samples=draw(64);
        const art=A.choose(reps,ids.map(i=>X[i]),y,p.offers);
        const state={peak:peak/total,forecast:k=>samples.map(({tree,j})=>a[j%m]*S.value(tree,ops,p.offers[k])+b[j%m])};
        return {total,art,state};
      }
      const cold=posterior(0),warm=posterior(1),mix=posterior(.5/.85);
      const ratio=t?Math.log(Math.max(1e-12,(warm.total/cold.total-.15)/.85)):0;
      const pred=q=>D.deploy(q.art,ids.map(i=>X[i]),y,p.offers),c=pred(cold),w=pred(warm);
      const disagreement=Math.log1p(100*P.avg(free.map(i=>(c[i]-w[i])**2)));
      const x=Math.log(1+1000*cold.state.peak),z=Math.log(1+1000*warm.state.peak);
      const features=[1,t/4,ratio,Math.min(0,ratio),x,z,disagreement,
        ratio*disagreement,ratio*t/4,Number(x>4),Math.abs(x-z),mem.confidence];
      const vote=policy(features);
      if(collect)collect({free:free.slice(),features,c,w});
      const chosen=vote===-1?cold:vote===1?warm:mix;
      trees.push(chosen.art.tree);decisions.push([ratio,vote]);
      if(t===4)return;
      const rank=T.rank(chosen.state,free),choice=forced?rank.find(v=>v.id===forced[t]):T.pick(rank,'info');
      const reply=buy(choice.id);
      trace.push([choice.id,choice.mu,choice.variance,reply]);
      free.splice(free.indexOf(choice.id),1);ids.push(choice.id+8);y.push(reply);
    }
    for(let t=0;t<=4;t++)step(t);
    return {trees,trace,decisions};
  }
  return {solve,count:()=>fits.size};
}
function score(x,w){return x.reduce((s,v,i)=>s+v*w[i],0)}
function fit(rows,shift=0){
 const d=rows[0].x.length,A=ar(d,i=>ar(d+1,j=>i===j?6:0));
 for(let i=0;i<rows.length;i++){
   const {x}=rows[i],y=rows[(i+shift)%rows.length].y;
   for(let j=0;j<d;j++)for(let k=0;k<=d;k++)A[j][k]+=x[j]*(k===d?y:x[k]);
 }
 for(let j=0;j<d;j++){
   const v=A[j][j];for(let k=j;k<=d;k++)A[j][k]/=v;
   for(let i=0;i<d;i++)if(i!==j){const a=A[i][j];for(let k=j;k<=d;k++)A[i][k]-=a*A[j][k]}
 }
 return A.map(r=>r[d]);
}
function practice(h,env){
 const mem=B.memory(h.past.map(v=>v.tree),'all'),out=[];
 for(const name of ['linked','independent']){
   const {p,w}=env[name],c=compiler(p,env.ops);
   for(const arm of ['empty','all']){
     const v=h[name].out[arm];
     const run=c.solve(mem,()=>arm==='empty'?-1:1,j=>w.replies[j],v.trace.map(t=>t[0]),s=>{
       const loss=b=>P.avg(s.free.map(i=>(b[i]-w.replies[i])**2));
       const diff=Math.log(.002+loss(s.c))-Math.log(.002+loss(s.w));
       out.push({x:s.features,y:Math.max(-3,Math.min(3,diff))});
     });
     if(JSON.stringify(run.trees)!==JSON.stringify(v.trees))throw Error('old path');
   }
 }
 return {id:h.id,out};
}
module.exports={compiler,fit,practice,score};
if(require.main===module){
 const a=require('./path_read.cjs').read(),F=require('./path_panel.cjs');
 for(const j of process.argv.slice(2))console.log(JSON.stringify(practice(a[j],F.environment(a[j].id,8))));
}