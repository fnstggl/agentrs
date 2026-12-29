'use strict';
const V=require('./group_stream.cjs'),Q=require('./group_learn.cjs'),W=require('./polarity.cjs'),P=require('./prior.cjs');
function diagnostic(m,rules){
 const score=(f,g)=>Math.abs(P.avg(m.s.test.map(x=>f(x)*W.run(g,x))));
 return m.functions.map(f=>Math.max(...rules.map(g=>score(f,g))));
}
function trial(id){
 const m=V.stream(id),q=Q.grow(m.observations);
 const known=[0,1].map(k=>W.learn(m.observations.filter((_,i)=>m.labels[i]===k)).best);
 return {id,assignment:Math.abs(P.avg(q.selected.map((v,i)=>m.labels[i]===v?1:-1))),
     lengths:q.rules.map(r=>r.length),found:diagnostic(m,q.rules),known:diagnostic(m,known),pooled:diagnostic(m,[q.pooled])};
}
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(trial(+id)));
module.exports={diagnostic};
