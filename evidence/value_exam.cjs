'use strict';
const W=require('./value_weights.json'),B=require('./value_stop.json'),
 A=require('./internal_panel.cjs'),R=require('./value_run.cjs'),assert=require('node:assert/strict');
function panel(h,stress=false){
 const stop=x=>x.reduce((s,v,i)=>s+v*B.weights[i],0)<=4*B.price;
 const live=W.full.immediate;
 const policies={live:[live],halt:[live,null,stop],early:[W.early.immediate],blind:[W.full.blindNow],
      upfront:[live,'upfront'],fixed:['fixed'],entropy:['entropy'],impact:['impact'],
      reduction:['reduction'],variance:['variance'],joint:[W.full.linear]};
 const results=R.experiment(h,policies,stress,!stress);
 const n=results.halt.ids.length;
 assert.deepEqual(results.live.ids.slice(0,n),results.halt.ids);
 assert.deepEqual(results.halt.score[n],results.live.score[n]);
 const out={};
 for(const k of Object.keys(policies).concat(stress?[]:['cross'])){
    const {score,ids}=results[k];
    out[k]={ids,loss:Object.values(score).map(a=>a.slice(0,2))};
 }
 return {out,ms:results.ms,trace:results.trace,decisions:results.decisions,
    signals:results.live.signals};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f)){
 console.log(JSON.stringify({id:h.id,related:panel(h),foreign:panel(h,true)}));
}
module.exports={panel};
