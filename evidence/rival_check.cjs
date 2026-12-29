'use strict';
// Independent cold readout solve. Verify actual IDs, replies, stopping and
// the reranked actions using the saved 11-row computation.
const fs=require('node:fs'),T=require('./temporal.cjs'),M=require('./moment.cjs'),P=require('./prior.cjs'),
 R=require('./rivals.cjs'),C=require('./clean_read.cjs'),E=require('./suspect_panel.cjs'),L=require('./reliable.cjs'),
 policy=require('./rival_policy.json');
function check(h){
  if(h.i%2)require('./law_check.cjs').test(h.i);
  const {p,host,twins}=E.scene(h.i),ops=L.parts(host).repair,X=p.X.concat(p.offers);
  let tests=0,err=0;
  function eq(a,b){
    if(!(Math.abs(a-b)<1e-8))throw Error('Mismatch '+[h.i,a,b]);
    err=Math.max(err,Math.abs(a-b));tests++;
  }
  if(h.out[0].trace[0][0]!==h.out[1].trace[0][0]||JSON.stringify(h.out[0].initial)!==JSON.stringify(h.out[1].initial))throw Error('prefix');
  const exec=(t,x)=>typeof t==='number'?x[t]:M.apply(ops[t[0]],exec(t[1],x),exec(t[2],x));
  const routes=[];
  for(const [j,w] of twins.entries()){
    const v=h.out[j],Y=p.y.concat(w.replies),ids=T.ar(8),paid=[];
    function verify(record){
      const [id,mu,spread,y]=record;
      if(!Number.isInteger(id)||id<0||id>=24||paid.includes(id)||!Number.isFinite(mu+spread)||spread<0)throw Error('offer');
      eq(y,w.replies[id]);
      return id;
    }
    for(const t of v.trace){const id=verify(t);ids.push(id+8);paid.push(id)}
    if(ids.length!==11)throw Error('budget');
    const free=T.ar(24).filter(i=>!paid.includes(i)),base=v.result[-1].tree;
    const live=R.workspace(ops,p,base,paid,ids.map(i=>Y[i]),free),blind=R.workspace(ops,p,v.initial,[],p.y,free);
    for(const [k,a] of Object.entries(policy)){
      if(k==='stop')continue;
      const scores=(k==='blind'?blind:live).features.map(x=>a.reduce((s,z,i)=>s+z*x[i],0));
      eq(free[scores.indexOf(Math.max(...scores))],v.pick[k]);
    }
    const expected=live.features[free.indexOf(v.pick.learn)].concat(1).reduce((s,x,i)=>s+x*policy.stop[i],0);
    eq(v.expected,expected);eq(v.pick.stop,expected>0?v.pick.learn:-1);eq(v.pick.halt,-1);
    if(Object.keys(v.result).length!==new Set(Object.values(v.pick)).size)throw Error('missing result');
    for(const id of new Set(Object.values(v.pick))){
      const a=v.result[id];C.lag(a.tree);
      if(id!==-1)eq(id,verify(a.decision));
      for(const stage of [0,1]){
        const I=stage?T.ar(32):id===-1?ids:ids.concat(id+8);
        const z=I.map(k=>exec(a.tree,X[k])),y=I.map(i=>Y[i]),u=P.avg(z),b=P.avg(y);
        let sx=0,d=.03;
        for(let k=0;k<I.length;k++){sx+=z[k]*(y[k]-b);d+=(z[k]-u)**2}
        eq(a.loss[stage],P.avg(w.query.map((x,i)=>(b+(exec(a.tree,x)-u)*sx/d-w.truth[i])**2)));
      }
    }
    const trueLag=w.lag.join();
    const ok=t=>C.lag(t).join()===trueLag;
    const best=[0,1].map(k=>Math.min(...Object.entries(v.result).filter(([n])=>n!=='-1').map(([,r])=>r.loss[k])));
    routes.push({initial:ok(base),reachable:live.models.some(q=>ok(q.t)),best,
      correct:Object.fromEntries(Object.entries(v.pick).map(([name,id])=>[name,ok(v.result[id].tree)]))});
  }
  return {i:h.i,tests,err,routes};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of fs.readFileSync(__dirname+'/'+f,'utf8').trim().split('\n').map(JSON.parse))console.log(JSON.stringify(check(h)));
