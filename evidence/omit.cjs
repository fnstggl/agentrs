'use strict';
// Post hoc replay. Read only the original buyer's IDs before grading.
// All component variants keep the identical estimated switching surface.
const fs=require('node:fs'),R=require('./revision.cjs'),M=require('./moment.cjs'),
  H=require('./curve_host.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs'),
  A=require('./alternatives.cjs'),B=require('./agreement.cjs'),D=require('./moment_trial.cjs');
function models(post){
  const {model:q,rows,base}=post;
  if(!post.C)return {hard:q,repair:q,drop:q,softDrop:q,trim:q,freeze:q};
  const early=rows.slice(0,96),[u,v,h]=q.split;
  const safe=rows.filter(([x,y])=>Math.abs(u*x+v*y-h-M.phi(v*x-u*y).reduce((s,a,j)=>s+a*q.m[j],0))>.04);
  return {hard:q,repair:B.refine(q,rows,base),drop:M.fit(early,base,q.m),
    softDrop:B.refine(q,early,base),trim:M.fit(safe,base,q.m),freeze:{...base,m:q.m}};
}
function read(i){
  return fs.readFileSync(__dirname+'/alternatives_'+Math.floor((i-104200)/8)+'.jsonl','utf8').trim().split('\n').map(JSON.parse).find(h=>h.i===i);
}
function replay(i){
  const h=read(i),host=H.teacher(i,h.shape),src=host.channel(1),post=A.recover(src),
    opts=models(post),smooth=R.surface(host.channel(0).rows).p,{public:p,twins}=host.scenario();
  const X=p.X.concat(p.offers),out={};
  for(const [k,op] of Object.entries(opts)){
    const reader=A.compile(smooth,[op],p,true);
    out[k]=twins.map((w,b)=>{
      const ids=T.ar(8).concat(h.out.full[b].own.trace.map(t=>8+t[0]));
      const x=ids.map(j=>X[j]),y=p.y.concat(ids.slice(8).map(j=>w.replies[j-8]));
      const q=A.choose(reader(ids,y).programs,x,y,p.offers);
      function grade(art){
        const loss=(a,z)=>P.avg(D.deploy(art,a,z,w.query).map((v,j)=>(v-w.truth[j])**2));
        return [loss(x,y),loss(X,p.y.concat(w.replies))];
      }
      const loss=grade(q);
      const frozen=grade({...q,tree:h.out.full[b].own.tree});
      if(k==='hard'||k==='repair'){
        const ref=k==='hard'?h.out.full[b].own:h.out.repair[b].fixed;
        if(JSON.stringify(q.tree)!==JSON.stringify(ref.tree)||loss.some((v,j)=>Math.abs(v-ref.loss[j])>1e-10))throw Error('changed replay');
      }
      return {tree:q.tree,loss,frozen};
    });
  }
  const r=P.rng(854123+i),probes=T.ar(1024,()=>[2*r()-1,2*r()-1]);
  const errors=Object.fromEntries(Object.entries(opts).map(([k,q])=>[k,P.avg(probes.map(x=>(M.apply(q,...x)-src.query(x))**2))]));
  return {i,split:!!post.C,errors,out};
}
module.exports={models,replay};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(replay(+i)));
