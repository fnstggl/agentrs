'use strict';
// Only the host and scorer know the target answers. Every policy gets
// one purchase callback. No refit or evaluation value returns to it.
const H=require('./learn_host.cjs'),J=require('./polarity_host.cjs'),A=require('./internal_panel.cjs'),
 W=require('./learn_weights.json'),B=require('./learn_belief.cjs'),L=require('./learn_action.cjs'),
 D=require('./orientation.cjs'),G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),
 {ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function investigate(h,p,buy,name){
 const live=B.build(h,p),plan=name==='guess'?B.build(h,p):live;
 const policy=name==='guess'?W.full:(W[name]||name);
 const trace=[],graphs={};
 for(let t=0;t<(name==='passive'?8:4);t++){
   const seed=923133+717*h.id+123*t;
   const q=name==='passive'?{x:p.offers[t]}:L.design(L.evaluate(plan,p),p,t,policy,seed);
   const {mu,variance,bounds,x}=q;
   const response=buy(x);
   trace.push({x,mu,variance,bounds,response});
   if(plan!==live)plan.next(x,mu,true);
   const graph=live.next(x,response,true);
   if([1,2,4,8].includes(t+1))graphs[t+1]=JSON.parse(JSON.stringify(graph));
 }
 return {trace,graphs};
}
function grade(h,p,w,run,ensemble){
 const q={};
 const loss=v=>P.avg(v.map((x,i)=>(x-w.truth[i])**2));
 for(const [n,g] of Object.entries(run.graphs)){
    const a=run.trace.slice(0,+n),offers=a.map(o=>o.x),X=p.X.concat(offers),Y=p.y.concat(a.map(o=>o.response));
    const d=D.cold(g,X,Y,w.query);
    const row=q[n]={loss:loss(d.soft),reuse:d.prob,site:g.site===w.site,wiring:JSON.stringify(g.tree)===JSON.stringify(w.tree)};
    if(+n>=4){
      row.refit=loss(D.cold(g,X.concat(w.follow.slice(0,32-X.length)),Y.concat(w.followY.slice(0,32-Y.length)),w.query).soft);
      const m=G.compile({...h.base,p:{X:p.X,offers}},h.rule),fresh=D.select(m,ar(X.length),Y,X);
      const next=loss(D.cold(fresh.artifact,X,Y,w.query).soft);
      row.restart=next;
      if(ensemble)row.ensemble=loss(D.average(m,fresh,w.query));
    }
 }
 return q;
}
function trial(h){
 const start=Date.now();require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id)),out={id:h.id};
 for(const [kind,w] of [['related',cases[0]],['foreign',cases[1]]]){
   const r=out[kind]={};
   for(const name of ['full','short','pooled','blind','wire','impact','zero','passive','guess']){
     const before=Date.now(),run=investigate(h,p,w.instrument(),name),elapsed=Date.now()-before;
     const score=grade(h,p,w,run,['passive','full','wire'].includes(name));
     r[name]={score,elapsed,intensity:run.trace.map(v=>Math.abs(v.x[12]))};
     if(name==='full')Object.assign(r[name],{trace:run.trace,graph:run.graphs[4]});
     if(name==='guess')assert.deepEqual(run.trace[0],r.full.trace[0]);
   }
 }
 assert.deepEqual(out.related.full.trace[0].x,out.foreign.full.trace[0].x);
 return {...out,ms:Date.now()-start};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
module.exports={trial,investigate,grade};
