'use strict';
const M=require('./moment.cjs'),F=require('./path_panel.cjs'),C=require('./clean_read.cjs'),
  fs=require('node:fs'),P=require('./prior.cjs'),T=require('./temporal.cjs'),B=require('./paths.cjs'),
  R=require('./reliable.cjs'),A=require('./alternatives.cjs');
const equal=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error('identity')};
function check(h){
  const group=F.indices(h.id);
  equal(h.past.map(v=>v.i).concat(h.target),group.map(q=>q.i));
  if(new Set(group.map(q=>JSON.stringify(q.g))).size!==9)throw Error('repeated tree');
  let tests=0,max=0;
  const eq=(a,b)=>{if(!(Math.abs(a-b)<1e-8))throw Error('value '+h.id+' '+a+' '+b);tests++;max=Math.max(max,Math.abs(a-b))};
  const u=P.rng(339381+421*h.id),l=1+Math.floor(u()*6);
  let m;do{m=1+Math.floor(u()*6)}while(l===m);
  const f=T.ar(25,()=>Math.floor(3*u()));
  const lag=g=>B.describe(g).desc.map(v=>f[v[l]*5+v[m]]);
  // Rebuild one donor per history and check its receipts with the earlier scorer.
  const j=h.id%8,a=F.environment(h.id,j),v=h.past[j];
  equal(a.linked.w.lag,lag(group[j].g));
  const old=R.build(a.ops,a.linked.p).read([]);
  const q=T.play(a.linked.p,old,i=>a.linked.w.replies[i],'info',v.trace.map(t=>t[0]));

  q.trace.forEach((t,j)=>eq(t[3],v.trace[j][3]));
  const played=B.compiler(a.linked.p,a.ops).solve(B.memory([],'empty'))(i=>a.linked.w.replies[i]);
  equal(played.trees[4],v.tree);equal(played.trace,v.trace);
  const held=F.environment(h.id,8);
  const target=lag(group[8].g);
  equal(held.linked.w.lag,target);
  equal(held.linked.p.X,held.independent.p.X);equal(held.linked.p.y,held.independent.p.y);
  require('./law_check.cjs').test(h.target);
  const stats={},mem=B.memory(h.past.map(t=>t.tree),'all');
  const policies=require('./decide_panel.cjs').policies(require('./decide_weights.json'));
  const exec=(t,x)=>typeof t==='number'?x[t]:M.apply(held.ops[t[0]],exec(t[1],x),exec(t[2],x));
  for(const k of ['linked','independent']){
    const {p,w}=held[k],out=h[k].out,X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
    if(Object.keys(out).length!==8)throw Error('arms');
    equal(out.fixed.trace.map(t=>t[0]),out.empty.trace.map(t=>t[0]));
    stats[k]={};
    const c=require('./decide.cjs').compiler(p,held.ops);
    const fresh=c.solve(mem,policies.full,i=>w.replies[i]);
    equal(out.full.trees,fresh.trees);equal(out.full.trace,fresh.trace);equal(out.full.decisions,fresh.decisions);
    // Sever the memory decision with the same purchased IDs in both arms.
    const ctrl=B.compiler(p,held.ops);
    for(const [name,q] of [['empty',B.memory([],'empty')],['all',mem]]){
      const v=ctrl.solve(q)(i=>w.replies[i]);
      equal(v.trees,out[name].trees);equal(v.trace,out[name].trace);
      const fixed=ctrl.solve(q,4,out.full.trace.map(t=>t[0]))(i=>w.replies[i]);
      for(let t=0;t<5;t++){
        if(out.full.decisions[t][1]===(name==='empty'?-1:1))equal(out.full.trees[t],fixed.trees[t]);
      }
    }
    for(const [name,run] of Object.entries(out)){
      if(run.trace.length!==4||run.trees.length!==5)throw Error('budget');
      const ids=T.ar(8);
      function verify(tree,J,loss){
        const x=J.map(i=>exec(tree,X[i])),y=J.map(i=>Y[i]),b=P.avg(y),a=P.avg(x);
        let n=0,d=.03;for(let t=0;t<J.length;t++){n+=x[t]*(y[t]-b);d+=(x[t]-a)**2}
        eq(loss,P.avg(w.query.map((z,j)=>(b+n/d*(exec(tree,z)-a)-w.truth[j])**2)));
      }
      for(let t=0;t<5;t++){
        verify(run.trees[t],ids,run.loss[t]);
        if(t<4){
          const [r,mu,s,y]=run.trace[t];
          if(!Number.isInteger(r)||r<0||r>23||ids.includes(r+8)||!Number.isFinite(mu+s)||s<0)throw Error('buyer');
          eq(y,w.replies[r]);ids.push(r+8);
        }
      }
      verify(run.trees[4],T.ar(32),run.common);
      stats[k][name]=run.trees.map(t=>+(C.lag(t).join()===w.lag.join()));
    }
  }
  // Initial medoid may differ as it is chosen on the visible offer pool.
  // The settled observations and the learned role distribution must agree.

  const initialMatch=[];
  for(const k of ['linked','independent']){
    const p=held[k].p;
    const v=B.compiler(p,held.ops).solve(mem,0)(()=>{throw Error('unpaid')});
    equal(v.trees[0],h[k].out.all.trees[0]);
    initialMatch.push(v.trees[0]);
  }
  const same=JSON.stringify(initialMatch[0])===JSON.stringify(initialMatch[1]);
  return {id:h.id,tests,max,same,stats};
}
if(require.main===module)for(const f of process.argv.slice(2)){
  for(const a of fs.readFileSync(__dirname+'/'+f,'utf8').trim().split('\n').map(JSON.parse))console.log(JSON.stringify(check(a)));
}
