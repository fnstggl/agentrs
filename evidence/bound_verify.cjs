'use strict';
// Independent batch path, replay from archived choices and learned rules.
// The incremental state, planner, fitted readout and target labels never
// enter batch graph selection.
const H=require('./bound_host.cjs'),S=require('./group_stream.cjs'),C=require('./density.cjs'),
 A=require('./internal_panel.cjs'),D=require('./orientation.cjs'),P=require('./prior.cjs'),E=require('./end_action.cjs'),
 W=require('./polarity.cjs'),M=require('./group_spectrum.cjs'),assert=require('node:assert/strict'),{ar}=require('./temporal.cjs');
const key=g=>JSON.stringify([g.tree,g.site]);
function check(h,row){
 require('./hinge.cjs').install();
 assert.equal(h.id,row.id);
 const env=S.stream(h.id),{p,cases}=H.family(h.id,env.s),query=cases[0].query;
 const worlds=[cases[0],cases[1],H.family(h.id,{...env.s,other:env.functions[2]}).cases[1]];
 const past=new Set(env.observations.flat().map(q=>q[0]));
 assert.ok(query.concat(p.offers).every(x=>!past.has(x[13])));
 assert.equal(env.observations.length,256);assert.ok(env.observations.every(x=>x.length===6));
 const original=(h.id%16===4);
 if(original)assert.deepEqual(W.learn(env.observations).best,M.learn(env.observations).best);
 let discrepancy=0,ties=0;
 for(const [j,name] of ['old','alternative','unrelated'].entries()){
   const w=worlds[j],{graph,trace}=row.log[j],full=row.arms[j].joint;
   assert.deepEqual(w.query,query);
   const x=trace.map(q=>q.x),y=x.map(w.instrument());
   assert.equal(x.length,2);assert.ok(trace.every(t=>t.forecast.flat().every(Number.isFinite)));
   assert.deepEqual(y,trace.map(t=>t.y));
   const libraries=row.rules.map(rule=>C.read({base:h.base,rule},p,x,y));
   const scores=libraries.map(z=>z.proper);
   const top=Math.max(...scores[0],...scores[1]);
   const masses=scores[0].map((v,i)=>Math.exp(v-top)+Math.exp(scores[1][i]-top));
   const which=libraries[0].bank.findIndex(v=>key(v.graph)===JSON.stringify(graph.slice(0,2)));
   assert.ok(which>=0);
   assert.ok(Math.max(...masses)-masses[which]<1e-9);
   const order=scores.map(z=>z[which]);
   ties+=+(Math.abs(order[0]-order[1])<1e-9);
   if(graph[1])assert.ok(Math.max(...order)-order[graph[2]]<1e-9);
   const g=libraries[Math.max(0,graph[2])].bank[which].graph;
   const fit=(X,Y)=>P.avg(D.cold(g,X,Y,query).soft.map((z,i)=>(z-w.truth[i])**2));
   for(const [idx,xx,yy] of [[0,x,y],[1,p.offers.slice(8),w.replies.slice(8)]]){
     const error=Math.abs(fit(p.X.concat(xx),p.y.concat(yy))-full[idx]);discrepancy=Math.max(discrepancy,error);
   }
   assert.ok(discrepancy<1e-10);
 }
 return {id:h.id,original,discrepancy,ties};
}
if(require.main===module){
 const sources=A.read('bound_sources.jsonl');
 for(const file of process.argv.slice(2))for(const row of A.read(file))console.log(JSON.stringify(check(sources.find(h=>h.id===row.id),row)));
}
module.exports={check};
