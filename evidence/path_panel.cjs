'use strict';
// A hidden relationship can persist across changing physical components.
// Whole computations never repeat within a history.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),E=require('./clean_exam.cjs'),
 H=require('./curve_host.cjs'),L=require('./reliable.cjs'),D=require('./moment_trial.cjs'),
 B=require('./paths.cjs');
const {ar}=T;
function rule(id){
  const r=P.rng(339381+421*id),a=1+Math.floor(r()*6);
  let b;do{b=1+Math.floor(r()*6)}while(a===b);
  const table=ar(25,()=>Math.floor(3*r()));
  return tree=>{
    const out=[];
    function walk(t,left,depth,parent,right,root,sum){
      if(typeof t==='number'){
        const f=[t,depth,right,parent,left,root,sum];
        out[t]=table[5*f[a]+f[b]];return;
      }
      walk(t[1],depth?left:0,depth+1,t[0],0,root,sum);
      walk(t[2],depth?left:1,depth+1,t[0],1,root,sum+1);
    }
    walk(tree,null,0,null,null,tree[0],0);return out;
  };
}
function indices(id){
  const accepted=[],seen=new Set(),graph=P.language([],4).graph;
  for(let i=300000+id*40;accepted.length<9;i++){
    const j=Math.floor(P.rng(9600+39*i)()*graph.length);
    if(seen.has(j))continue;
    if(i>=300000+(id+1)*40)throw Error('index');
    seen.add(j);accepted.push({i,g:graph[j]});
  }
  return accepted;
}
function environment(id,k){
  const {i,g}=indices(id)[k],host=k===8?E.corner(i):H.teacher(i,'arc'),h=host.scenario();
  const ops=L.parts(host).repair,original=h.twins[0],lag=rule(id)(g);
  const move=x=>x.map((_,j)=>x[j%4+4*((Math.floor(j/4)+3+original.lag[j%4]-lag[j%4])%3)]);
  // A bijection on exchangeable time slots. Settled rows stay identical.
  // Each active sensor was already independent at each of its three times.
  const p={X:h.public.X,y:h.public.y,offers:h.public.offers.map(move)};
  const query=original.query.map(move);
  for(const x of h.public.X.concat(h.public.offers,original.query)){
    const v=move(x);
    for(let j=0;j<4;j++)if(x[original.lag[j]*4+j]!==v[lag[j]*4+j])throw Error('rotation');
  }
  return {i,ops,linked:{p,w:{...original,query,lag}},independent:{p:h.public,w:original}};
}
function trial(id){
  const start=Date.now(),past=[],empty=B.memory([],'empty');
  for(let k=0;k<8;k++){
    const {i,ops,linked:{p,w}}=environment(id,k),compile=B.compiler(p,ops);
    const a=compile.solve(empty)(j=>w.replies[j]);
    past.push({i,tree:a.trees[4],trace:a.trace});
  }
  // Only past program decisions cross this boundary.
  const old=past.map(v=>v.tree),mem={empty};
  for(const k of ['early','sensor','marginal','shuffle','mislead','best','all'])mem[k]=B.memory(old,k);
  const held=environment(id,8),{ops}=held;
  function test({p,w}){
    const c=B.compiler(p,ops),X=p.X.concat(p.offers),out={};
    const run=(q,forced)=>c.solve(q,4,forced)(j=>w.replies[j]);
    for(const [k,q] of Object.entries(mem))out[k]=run(q);
    out.fixed=run(mem.all,out.empty.trace.map(t=>t[0]));
    for(const v of Object.values(out)){
      const ids=T.ar(8).concat(v.trace.map(t=>8+t[0])),Y=p.y.concat(w.replies);
      function score(tree,idx){
        const pred=D.deploy({ops,tree},idx.map(i=>X[i]),idx.map(i=>Y[i]),w.query);
        return P.avg(pred.map((z,j)=>(z-w.truth[j])**2));
      }
      v.loss=v.trees.map((t,j)=>score(t,ids.slice(0,8+j)));
      v.common=score(v.trees[4],ar(32));
    }
    return {out,unique:c.count()};
  }
  const linked=test(held.linked),independent=test(held.independent);
  return {id,past,target:held.i,top:mem.all.top,confidence:mem.all.confidence,linked,independent,ms:Date.now()-start};
}
module.exports={trial,environment,indices};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(trial(+id)));
