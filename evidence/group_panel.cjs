'use strict';
const A=require('./internal_panel.cjs'),H=require('./group_host.cjs'),S=require('./group_stream.cjs'),
 M=require('./group_book.cjs'),W=require('./group_spectrum.cjs'),B=require('./group_belief.cjs'),
 E=require('./end_action.cjs'),D=require('./orientation.cjs'),P=require('./prior.cjs'),
 assert=require('node:assert/strict'),{ar}=require('./temporal.cjs'),diagnostic=require('./group_smoke.cjs').diagnostic;
function play(base,p,rules,buy,mode='active',forced=null){
 const seed=p.offers[0][13];
 const b=B.build(base,p,rules),graphs=[],trace=[];
 for(let t=0;t<8;t++){
   const items=forced||mode==='passive'?null:E.pool(b,p,t,seed);
   let index=forced?forced[t]:items?E.pick(items,'clean',t):t;
   if(mode==='blind'){
     const w=require('./learn_weights.json').blind[t===0?0:t<3?1:2];
     const scores=items.map(({x})=>{
       const dif=ar(4,i=>Math.max(x[i],x[i+4],x[i+8])-Math.min(x[i],x[i+4],x[i+8]));
       const features=[Math.abs(x[12]),Math.min(...dif),Math.max(...dif),P.avg(dif),Math.abs(x[12])<1e-8?1:0,P.avg(x.slice(0,12).map(Math.abs))];
       return w.reduce((s,v,i)=>s+v*features[i],0);
     });
     index=scores.indexOf(Math.max(...scores));
   }
   const x=items?items[index].x:E.settings(p,t,seed)[index];
   const forecast=items?[items[index].mu,...items[index].split]:null;
   const y=buy(x);trace.push({index,forecast,y});
   const g=b.next(x,y,true);
   graphs.push(JSON.parse(JSON.stringify(g)));
 }
 return {graphs,trace,X:b.X,Y:b.Y};
}
function trial(h){
 require('./hinge.cjs').install();
 const start=Date.now(),env=S.stream(h.id),{p,cases}=H.family(h.id,env.s);
 const worlds=[cases[0],cases[1],H.family(h.id,{...env.s,other:env.functions[2]}).cases[1]];
 const learned=M.learn(env.observations);
 learned.privileged=[0,1].map(k=>W.learn(env.observations.filter((_,i)=>env.labels[i]===k)).best);
 const out={id:h.id,quality:{},fitMs:Date.now()-start};
 for(const [k,pair] of Object.entries(learned))out.quality[k]=diagnostic(env,pair);
 const labels=['old','alternative','unrelated'];
 for(const [j,w] of worlds.entries()){
   assert.deepEqual(w.first,p.y);
   const r=out[labels[j]]={};
   function score(g,X,Y){
      const d=D.cold(g,X,Y,w.query);
      return P.avg(d.soft.map((v,k)=>(v-w.truth[k])**2));
   }
   function grade(run,graphs=run.graphs){
     const g=graphs[7];
     const points=[2,4,8].map(t=>score(graphs[t-1],run.X.slice(0,8+t),run.Y.slice(0,8+t)));
     const common=score(g,p.X.concat(p.offers.slice(8)),p.y.concat(w.replies.slice(8)));
     const late=score(g,run.X.concat(p.offers.slice(8)),run.Y.concat(w.replies.slice(8)));
     return points.concat(common,late);
   }
   const live=play(h.base,p,learned.full,w.instrument());
   r.full=grade(live);
   const indices=live.trace.map(q=>q.index);
   const twin=play(h.base,p,learned.full,worlds[j===0?1:0].instrument(),'fixed',indices);
   r.cross=grade(live,twin.graphs);
   // Exchange only an active switch program while retaining the complete target graph.
   r.exchange=grade(live,live.graphs.map((g,t)=>g.site&&twin.graphs[t].site?{...g,rule:twin.graphs[t].rule}:g));
   r.blind=grade(play(h.base,p,learned.full,w.instrument(),'blind'));
   const restored=play(h.base,p,learned.full,w.instrument(),'fixed',indices);
   assert.deepEqual(restored.graphs,live.graphs);
   const removed=play(h.base,p,learned.one,w.instrument(),'fixed',indices);
   r.removed=grade(live,removed.graphs);
   for(const k of ['first','one','random','early','replay','privileged'])r[k]=grade(play(h.base,p,learned[k],w.instrument()));
   r.passive=grade(play(h.base,p,learned.full,w.instrument(),'passive'));
   r.trace=live.trace;
   const g=live.graphs[7];
   r.graph=[g.tree,g.site,learned.full.findIndex(q=>JSON.stringify(g.rule)===JSON.stringify(q))];
 }
 assert.equal(out.old.trace[0].index,out.alternative.trace[0].index);
 assert.equal(out.old.trace[0].index,out.unrelated.trace[0].index);
 out.rules=learned.full;out.ms=Date.now()-start;
 return out;
}
module.exports={trial,play};
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h)));
