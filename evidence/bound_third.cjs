'use strict';
// Follow-up. Reuse only the two recorded paid measurements. Authorize
// a third purchase from the next six addresses. For both addresses score
// the same physical setting and force the same intervention magnitude.
const B=require('./group_belief.cjs'),V=require('./bound_plan.cjs'),T=require('./bound_trial.cjs'),
 H=require('./bound_host.cjs'),P=require('./prior.cjs'),S=require('./group_stream.cjs'),
 W=require('./group_spectrum.cjs'),A=require('./internal_panel.cjs'),assert=require('node:assert/strict');
function design(b,p,rules,trace){
 const prior=trace.reduce((best,q)=>Math.abs(q.x[12])>Math.abs(best.x[12])?q:best);
 const a=x=>W.run(rules[0],x)*W.run(rules[1],x);
 const prev=a(prior.x[13]),opts=p.offers.slice(2,8);
 const ix=target=>{const t=opts.findIndex(x=>a(x[13])===target);return t<0?2:t+2};
 const dir=ix(-prev),same=ix(prev);
 // Use both sign relationships equally in physical design.
 const sim=V.simulate(b,p,48),r=P.rng(10467+p.offers[0][13]);
 let best;
 for(let j=0;j<48;j++){
    const q=j<8?p.X[j].slice(0,12):j<24?p.offers[j].slice(0,12):Array.from({length:12},()=>r()*2-1);
    const z=q.concat(j%2?1:-1);
    const worlds=[dir,same].map(i=>sim.model(z.concat(p.offers[i][13])));
    const score=P.avg(worlds.map(m=>sim.risk(m,null,'conditional')));
    if(!best||score<best.score)best={score,z,predictions:worlds.map(m=>m.forecast)};
 }
 return {...best,dir,same};
}
function trial(h,row){
 require('./hinge.cjs').install();
 const env=S.stream(h.id),{p,worlds}=T.cases(h,row,H,false);
 const arms=[];
 for(const [i,w] of worlds.entries()){
   const {trace}=row.log[i],b=B.build(h.base,p,row.rules);
   const read=w.instrument();
   for(const q of trace){assert.equal(read(q.x),q.y);b.next(q.x,q.y,true)}
   const d=design(b,p,row.rules,trace),cache={},scores={};
   for(const [name,j] of [['dir',d.dir],['same',d.same],['assigned',2]]){
      if(!cache[j]){
         const test=env.s.test.slice();
         [test[432],test[430+j]]=[test[430+j],test[432]];
         const host=H.family(h.id,{...env.s,test,other:i===2?env.functions[2]:env.s.other}).cases[i===2?1:i];
         const buy=host.instrument();for(const q of trace)assert.equal(buy(q.x),q.y);
         const x=d.z.concat(p.offers[j][13]),y=buy(x);
         const g=b.next(x,y,false);
         const grade=T.grade(p,w,row.rules,{g,trace:trace.concat({x,y})}).slice(0,3);
         cache[j]={grade,y,rule:row.rules.findIndex(u=>JSON.stringify(g.rule)===JSON.stringify(u))};
      }
      scores[name]=cache[j];
   }
   arms.push({d,scores});
 }
 return {id:h.id,arms};
}
module.exports={design,trial};
if(require.main===module){
 const sources=A.read('bound_sources.jsonl');
 for(const file of process.argv.slice(2))for(const row of A.read(file))console.log(JSON.stringify(trial(sources.find(h=>h.id===row.id),row)));
}
