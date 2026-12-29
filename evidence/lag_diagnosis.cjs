'use strict';
// Post-evaluation interventions using simulator truth. No practice or evidence credit.
const fs=require('node:fs'),T=require('./temporal.cjs'),L=require('./lag_trial.cjs'),
      P=require('./prior.cjs'),R=require('./revision.cjs'),I=require('./inverse.cjs');
const ar=T.ar;
function audit(h){
  const {public:p,ops,twins}=T.host(h.i),env=R.histories(h.i).env;
  const X=p.X.concat(p.offers),G=P.language(ops,4).graph;
  const index=Math.floor(P.rng(9600+39*h.i)()*G.length);
  const exact=T.compile(env.law,p,3);
  return h.tests.map((w,b)=>{
    const r=w.result.live,g=r.tree,ids=ar(8).concat(r.trace.map(c=>8+c[0]));
    const sim=twins[b],x=ids.map(j=>X[j]),y=ids.map(j=>p.y.concat(sim.replies)[j]);
    const prior=L.isolate(g,[]),right=T.bind(G[index],sim.lag);
    const score=(tree,op=ops)=>I.score([{tree,ops:op,law:{centers:[],w:[0,0,0]}}],x,y,sim);
    const fitted=L.single(exact(ids,y).programs,x,y,p.offers);
    // Find a potentially diagnostic observation left behind after the four choices.
    const pred=t=>I.deploy([{tree:t,ops,law:{centers:[],w:[0,0,0]}}],x,y,p.offers);
    const guess=pred(g),alt=pred(right);
    const diff=ar(24,j=>Math.abs(guess[j]-alt[j]));
    const shown=r.trace.map(t=>diff[t[0]]),left=diff.filter((v,j)=>!ids.includes(j+8));
    return {i:h.i,b,live:r.loss[0],lagMatch:w.ownLag.join()===sim.lag.join(),
      computationMatch:JSON.stringify(prior)===JSON.stringify(G[index]),
      correctLag:score(T.bind(prior,sim.lag)),correctTree:score(right),
      correctComponents:score(fitted.tree,env.law),both:score(right,env.law),
      maxBought:Math.max(...shown),maxRemaining:Math.max(...left)};
  });
}
if(require.main===module){
  const rows=ar(8,i=>fs.readFileSync(__dirname+'/lag_trial_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
  for(const h of rows)for(const row of audit(h))console.log(JSON.stringify(row));
}
