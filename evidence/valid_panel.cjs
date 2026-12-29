'use strict';
const S=require('./group_stream.cjs'),L=require('./group_learn.cjs'),T=require('./bound_trial.cjs'),
 A=require('./internal_panel.cjs'),H=require('./valid_host.cjs'),C=require('./valid_strategy.cjs'),
 P=require('./prior.cjs'),assert=require('node:assert/strict'),E=require('./bound_panel.cjs');
function trial(h){
 require('./hinge.cjs').install();const start=performance.now(),rules=L.grow(S.stream(h.id).observations).rules;
 const {p,worlds,seed}=T.cases(h,{rules},H,false),out={id:h.id,rules,arms:[],logs:[]};
 const all=[],cost={};
 function time(k,fn){const t=performance.now(),v=fn();cost[k]=(cost[k]||0)+performance.now()-t;return v}
 let first;
 for(const [i,w] of worlds.entries()){
   const joint=time('start',()=>T.run(h.base,p,rules,w.instrument(),'conditional',seed,first));
   first=joint.first;
   const trace=joint.trace,d=time('thirdPlan',()=>C.propose(h.base,p,rules,trace));
   const row={},log={trace,d};
   out.arms.push(row);out.logs.push(log);
   function observe(history,x){
     const buy=w.instrument();
     for(const q of history)assert.equal(buy(q.x),q.y);
     return {x,y:buy(x)};
   }
   const compact=g=>[g.tree,g.site,rules.findIndex(r=>JSON.stringify(r)===JSON.stringify(g.rule))];
   function grade(g,path){
      const common=p.offers.slice(8).map((x,t)=>({x,y:w.replies[8+t]}));
      const mse=u=>P.avg(u.map((v,j)=>(v-w.truth[j])**2));
      const views=[path,common];
      const q=views.map(a=>C.score(g,p,a,w.query));
      return {soft:q.map(v=>mse(v.soft)),free:q.map(v=>mse(v.free)),prob:q[0].prob};
   }
   function third(j){
     const z=observe(trace,d.z.concat(p.offers[j][13])),b=C.state(h.base,p,rules,trace);
     const g=b.next(z.x,z.y,true),path=trace.concat(z);
     return {path,loss:grade(g,path).soft};
   }
   const three=third(d.dir);
   row.chosen=three.loss;row.assigned=third(2).loss;row.same=third(d.same).loss;
   const path=three.path,plan=time('fourthPlan',()=>C.follow(h.base,p,rules,path));
   const buy=x=>{
     const q=observe(path,x),g=plan.b.next(x,q.y,false);
     return {q,g,report:grade(g,path.concat(q))};
   };
   const r=buy(plan.pair.x),reject=C.audit(plan.pair,r.q.y);
   row.audit=reject?r.report.free:r.report.soft;
   row.noAudit=r.report.soft;row.alwaysFree=r.report.free;
   row.search=buy(plan.best.x).report.soft;
   row.regular=buy(plan.regular.x).report.soft;
   // Earlier buyer with four purchases at the scheduled addresses.
   const old=time('group',()=>E.prior(h.base,p,rules,w.instrument(),'group',seed))[1];
   row.old=grade(old.g,old.trace).soft;
   Object.assign(log,{third:path[2],pair:plan.pair,fourth:r.q.y,prior:r.report.prob,graph:compact(r.g),reject});
   all.push(r.report);
 }
 // Replace only the accept/reject decision by another recipient's;
 // keep the real measurements, tree and underlying fit identical.
 for(let i=0;i<3;i++){
   const r=all[i],a=out.arms[i];
   a.rotated=out.logs[(i+1)%3].reject?r.free:r.soft;
   assert.deepEqual(out.logs[i].reject?r.free:r.soft,a.audit);
 }
 out.times=cost;out.ms=performance.now()-start;return out;
}
module.exports={trial};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
