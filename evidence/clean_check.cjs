'use strict';
// Cold replay using recursive evaluation and a separate two-parameter solve.
const fs=require('node:fs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),
  M=require('./moment.cjs'),L=require('./reliable.cjs'),H=require('./curve_host.cjs'),
  E=require('./clean_exam.cjs');
function read(){
  const histories=T.ar(16,j=>fs.readFileSync(__dirname+'/clean_'+j+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
  if(histories.length!==64||histories.some((h,j)=>h.i!==105600+j||h.shape!==(j%2?'corner':'arc')))throw Error('history');
  return histories;
}
function verify(h){
  if(h.i%2)require('./law_check.cjs').test(h.i);
  const host=h.i%2?E.corner(h.i):H.teacher(h.i,'arc'),parts=L.parts(host);
  const {public:p,twins}=host.scenario(),X=p.X.concat(p.offers);
  let tests=0,max=0;
  function check(a,b){
    if(!Number.isFinite(a-b)||Math.abs(a-b)>1e-8)throw Error('mismatch '+h.i+' '+a+' '+b);
    tests++;max=Math.max(max,Math.abs(a-b));
  }
  for(const [b,w] of twins.entries()){
    const y=p.y.concat(w.replies);
    if(h.lag[b].join()!==w.lag.join())throw Error('lag');
    for(const [name,arm] of Object.entries(h.out)){
      const op=name==='trim'?parts.trim:parts.repair;
      const exec=(t,x)=>typeof t==='number'?x[t]:M.apply(op[t[0]],exec(t[1],x),exec(t[2],x));
      function grade(tree,ids,record){
        const u=ids.map(i=>exec(tree,X[i])),v=ids.map(i=>y[i]);
        const mu=P.avg(u),mv=P.avg(v);let a=0,d=.03;
        for(let i=0;i<u.length;i++){a+=u[i]*(v[i]-mv);d+=(u[i]-mu)**2}
        const loss=P.avg(w.query.map((x,j)=>(mv+a/d*(exec(tree,x)-mu)-w.truth[j])**2));
        check(loss,record);
      }
      const q=arm[b];
      for(const v of [q,q.fixed].filter(Boolean)){
        const ids=v.trace.map(t=>t[0]);
        if(ids.length!==4||new Set(ids).size!==4||ids.some(i=>!Number.isInteger(i)||i<0||i>=24))throw Error('offers');
        v.trace.forEach(([i,m,s,z])=>{if(!Number.isFinite(m+s)||s<0)throw Error('prediction');check(z,w.replies[i])});
        const x=T.ar(8).concat(ids.map(i=>8+i));
        grade(v.tree,x,v.loss[0]);grade(v.tree,T.ar(32),v.loss[1]);
        if(name!=='original'){grade(v.initial,T.ar(8),v.start);grade(v.initial,x,v.frozen)}
      }
      if(name==='learn'){
        grade(q.replay.tree,T.ar(12,i=>i%8),q.replay.now);grade(q.replay.tree,T.ar(32),q.replay.common);
        grade(q.full.tree,T.ar(32),q.full.now);check(q.full.now,q.full.common);
        if(q.fixed.trace.some((t,i)=>t[0]!==h.out.ordinary[b].trace[i][0]))throw Error('fixed');
      }
    }
  }
  return {i:h.i,tests,max};
}
module.exports={verify,read};
if(require.main===module)console.log(JSON.stringify(read().map(verify)));
