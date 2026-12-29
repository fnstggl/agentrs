'use strict';
// Reconstruct the temporal tasks and directly evaluate serialized programs.
// The recursive evaluator below uses the original coordinate expansion and
// raw moments rather than the compiled inference path.
const fs=require('node:fs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),
 H=require('./curve_host.cjs'),M=require('./moment.cjs'),R=require('./revision.cjs'),
 L=require('./moment_train.cjs'),D=require('./moment_trial.cjs');
function verify(h){
  const host=H.teacher(h.i,h.shape),source=host.channel(1),{public:p,twins}=host.scenario();
  const options=L.choices(source,require('./moment_memory.json').prior);
  const smooth=R.surface(host.channel(0).rows).p;
  let checks=0,max=0;
  const check=(x,y)=>{
    if(!Number.isFinite(x-y)||Math.abs(x-y)>1e-9)throw Error('mismatch '+h.i);
    checks++;max=Math.max(max,Math.abs(x-y));
  };
  for(const [name,component] of Object.entries(options)){
    const ops=[smooth,component];
    function execute(t,x){
      return typeof t==='number'?x[t]:M.apply(ops[t[0]],execute(t[1],x),execute(t[2],x));
    }
    for(const [b,w] of twins.entries()){
      const X=p.X.concat(p.offers),y=p.y.concat(w.replies);
      if(w.lag.join()!==h.lag[b].join())throw Error('delays');
      for(const path of ['own','fixed']){
        const {tree,loss,trace}=h.out[name][b][path];
        for(const [id,,,response] of trace)check(response,w.replies[id]);
        function score(idx){
          const a=idx.map(j=>execute(tree,X[j])),z=idx.map(j=>y[j]);
          const u=P.avg(a),v=P.avg(z);
          let xy=0,xx=.03;
          for(let j=0;j<a.length;j++){xy+=a[j]*(z[j]-v);xx+=(a[j]-u)**2}
          return P.avg(w.query.map((x,j)=>(v+xy/xx*(execute(tree,x)-u)-w.truth[j])**2));
        }
        check(score(T.ar(8).concat(trace.map(z=>8+z[0]))),loss[0]);
        check(score(T.ar(32)),loss[1]);
      }
    }
  }
  return {checks,max};
}
function pilot(){
  const i=100205,h=H.teacher(i,'linear').scenario(),w=T.host(i);
  if(JSON.stringify(h.public)!==JSON.stringify(w.public))throw Error('settled');
  for(let j=0;j<2;j++)for(const a of ['replies','truth']){
    if(h.twins[j][a].some((v,k)=>Math.abs(v-w.twins[j][a][k])>1e-12))throw Error('linear mismatch');
  }
  const src=H.teacher(i,'wave').channel(1),first=src.rows.slice(0,96),p=R.surface(first).p;
  const run=(flip=false)=>{
    const buy=src.budget();let n=0;
    return M.estimate(first,p,x=>{
      const v=buy(x);
      if(flip&&++n===1)return M.apply({left:p.left},...x)+M.apply({left:p.right},...x)-v;
      return v;
    },M.standard());
  };
  const a=run(),b=run(true),t=run();
  if(JSON.stringify(a)!==JSON.stringify(t)||a.queries[0].x.join()!==b.queries[0].x.join()||
     a.queries[1].x.join()===b.queries[1].x.join())throw Error('intervention failed');
  // Compiled reader must reduce to the original on a straight gate.
  const A=T.compile(w.ops,w.public,3),B=D.compile(w.ops,w.public);
  for(const k of [8,10,12]){
    const y=w.public.y.concat(w.twins[0].replies).slice(0,k);
    const base=A(T.ar(k),y),compiled=B(T.ar(k),y);
    if(JSON.stringify(base.programs.map(q=>q.tree))!==JSON.stringify(compiled.programs.map(q=>q.tree)))throw Error('changed export');
    for(const j of T.ar(24))if(base.forecast(j).some((v,r)=>Math.abs(v-compiled.forecast(j)[r])>1e-10))throw Error('changed forecast');
  }
}
module.exports={pilot,verify};
if(require.main===module){
  pilot();
  const a=T.ar(8,i=>fs.readFileSync(__dirname+'/moment_trial_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
  if(a.length!==64||a.some((h,i)=>h.i!==103000+i))throw Error('histories');
  const b=a.map(verify);
  console.log({max:Math.max(...b.map(v=>v.max)),checks:b.reduce((s,v)=>s+v.checks,0)});
}
