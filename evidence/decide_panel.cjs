'use strict';
const B=require('./paths.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),D=require('./moment_trial.cjs'),
 {environment}=require('./path_panel.cjs'),M=require('./decide.cjs'),W=require('./decide_weights.json');
const {ar}=T;
function policies(w){
  const learned=v=>x=>M.score(x,v)>0?1:-1;
  return {empty:()=>-1,all:()=>1,equal:()=>0,test:x=>x[2]>=0?1:-1,early:learned(w.early),
     crossed:learned(w.cross),full:learned(w.full)};
}
function trial(id){
  const start=Date.now(),past=[],empty=B.memory([],'empty');
  for(let k=0;k<8;k++){
    const {i,ops,linked:{p,w}}=environment(id,k),compile=B.compiler(p,ops);
    const a=compile.solve(empty)(j=>w.replies[j]);
    past.push({i,tree:a.trees[4],trace:a.trace});
  }
  // Only past program decisions cross this boundary.
  const mem=B.memory(past.map(v=>v.tree),'all'),held=environment(id,8),{ops}=held;
  function test({p,w}){
    const c=M.compiler(p,ops),X=p.X.concat(p.offers),out={},methods=policies(W);
    for(const [k,fn] of Object.entries(methods))out[k]=c.solve(mem,fn,j=>w.replies[j]);
    out.fixed=c.solve(mem,methods.full,j=>w.replies[j],out.empty.trace.map(t=>t[0]));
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
  return {id,past,target:held.i,linked,independent,ms:Date.now()-start};
}
module.exports={trial,policies};
if(require.main===module)for(const s of process.argv.slice(2))console.log(JSON.stringify(trial(+s)));