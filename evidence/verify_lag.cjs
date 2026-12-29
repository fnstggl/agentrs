'use strict';
// Rebuild the environment. Independently evaluate serialized single trees
// using centered moments and direct execution, without rerunning search.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),fs=require('node:fs');
function verify(h){
  const {ops,public:p,twins}=T.host(h.i),X=p.X.concat(p.offers);
  let worst=0,checks=0;
  const eq=(a,b)=>{
    if(!Number.isFinite(a-b)||Math.abs(a-b)>1e-9)throw Error(JSON.stringify([h.i,a,b]));
    worst=Math.max(worst,Math.abs(a-b));checks++;
  };
  h.tests.forEach((t,i)=>{
    const w=twins[i],Y=p.y.concat(w.replies),all=T.ar(32);
    function grade(g,J){
      const run=v=>P.run(g,ops,v),z=J.map(j=>run(X[j])),y=J.map(j=>Y[j]);
      const u=P.avg(z),v=P.avg(y);
      let varX=.03,cov=0;
      for(let j=0;j<z.length;j++){
        varX+=(z[j]-u)**2;cov+=(z[j]-u)*y[j];
      }
      return P.avg(w.query.map((x,j)=>(v+(run(x)-u)*cov/varX-w.truth[j])**2));
    }
    const ids=trace=>T.ar(8).concat(trace.map(v=>v[0]+8));
    function check(g,J,loss){
      eq(grade(g,J),loss[0]);eq(grade(g,all),loss[1]);
    }
    for(const r of Object.values(t.result)){
      for(const row of r.trace)eq(row[3],w.replies[row[0]]);
      check(r.tree,ids(r.trace),r.loss);
    }
    const v=t.result.live,J=ids(v.trace),core=rebase(v.tree);
    function rebase(g){return typeof g==='number'?g%4:[g[0],rebase(g[1]),rebase(g[2])]}
    const q={fixed:t.locked,wrong:t.foreign,swap:T.bind(core,t.otherLag),noDelay:core};
    for(const [k,g] of Object.entries(q))check(g,J,t.alternatives[k]);
    eq(grade(t.locked,T.ar(8)),t.eight);
    if(JSON.stringify(w.lag)!==JSON.stringify(t.trueLag))throw Error('host mismatch');
  });
  return {worst,checks};
}
if(require.main===module){
  const a=T.ar(8,i=>fs.readFileSync(__dirname+'/lag_trial_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
  if(a.length!==64||a.some((h,i)=>h.i!==100200+i))throw Error('histories');
  const b=a.map(verify);
  console.log({max:Math.max(...b.map(v=>v.worst)),checks:b.reduce((s,v)=>s+v.checks,0)});
}
module.exports={verify};
