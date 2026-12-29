'use strict';
// Reconstruct the temporal tasks and directly evaluate serialized programs.
// The recursive evaluator below uses the original coordinate expansion and
// raw moments rather than the compiled inference path.
const fs=require('node:fs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),
 H=require('./curve_host.cjs'),M=require('./moment.cjs'),R=require('./revision.cjs'),
 A=require('./alternatives.cjs'),B=require('./agreement.cjs');
function verify(h){
  const host=H.teacher(h.i,h.shape),source=host.channel(1),{public:p,twins}=host.scenario();
  const post=A.recover(source);
  const smooth=R.surface(host.channel(0).rows).p;
  let checks=0,max=0;
  const check=(x,y)=>{
    if(!Number.isFinite(x-y)||Math.abs(x-y)>1e-9)throw Error('mismatch '+h.i);
    checks++;max=Math.max(max,Math.abs(x-y));
  };
  for(const name of Object.keys(h.out)){
    const parts=['covariance','rotate','repeat'].includes(name)?A.variants(post,h.i*17+8381,name):
      [name==='repair'&&post.C?B.refine(post.model,post.rows,post.base):post.model];
    for(const [b,w] of twins.entries()){
      const X=p.X.concat(p.offers),y=p.y.concat(w.replies);
      if(w.lag.join()!==h.lag[b].join())throw Error('delays');
      for(const path of ['own','fixed']){
        const record=h.out[name][b][path];
        if(!record)continue;
        const {tree,loss,trace,variant}=record,ops=[smooth,parts[variant]];
        function execute(t,x){
          return typeof t==='number'?x[t]:M.apply(ops[t[0]],execute(t[1],x),execute(t[2],x));
        }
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
function read(prefix,j){
  return fs.readFileSync(__dirname+'/'+prefix+'_'+j+'.jsonl','utf8').trim().split('\n').map(JSON.parse);
}
function pilot(){
  for(const i of [103018,103043]){
    const orig=read('moment_trial',Math.floor((i-103000)/8)).find(x=>x.i===i);
    const replay=A.panel(i,orig.shape,['full']);
    replay.out.full.forEach((q,j)=>{
      for(const field of ['loss','tree','trace']){
        if(JSON.stringify(q.own[field])!==JSON.stringify(orig.out.plain[j].own[field]))throw Error('pilot drift '+field);
      }
    });
  }
}
if(require.main===module){
  pilot();
  const a=T.ar(12,i=>read('alternatives',i)).flat();
  if(a.length!==96||a.some((h,i)=>h.i!==104200+i))throw Error('histories');
  const b=a.map(verify);
  console.log({max:Math.max(...b.map(v=>v.max)),checks:b.reduce((s,v)=>s+v.checks,0)});
}
