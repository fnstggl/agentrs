'use strict';
const V=require('./value.cjs'),U=require('./value_trust.cjs'),P=require('./prior.cjs'),
 {ar}=require('./temporal.cjs');
function acquire({p,models},buy,policy,lock=null,limit=8,stop=null){
 const y=p.y.slice(),ids=ar(8),trace=[],snapshots={},decisions={};
 let upfront;
 for(let i=0;i<limit;i++){
   const rows=V.choices(models,p,ids,y);
   if(i===0)upfront=rows;
   const free=upfront.filter(v=>!ids.includes(8+v.j));
   const j=typeof lock==='object'&&lock!==null?lock[i]:V.pick(lock==='upfront'?free:rows,policy).j;
   const action=rows.find(o=>o.j===j);
   if(!action)throw Error('missing offer');
   const {mu,variance,predicted}=action;
   const forecast=[j,mu,variance,...predicted];
   const actual=buy(j);
   trace.push([...forecast,actual]);ids.push(8+j);y.push(actual);
   if([2,4,8].includes(i+1)){
      const q=U.decide(models,trace,p);
      const own=V.estimate(models,ids,y);
      const wins=+(q.odds>0);
      const chosen=JSON.parse(JSON.stringify(q.chosen));
      const forecasts=trace.map(a=>Math.abs(a[1]-a[5]));
      const signals=[1,own.peak,Math.tanh(q.odds/2),Math.abs(Math.tanh(q.odds/2)),
         Math.tanh(P.avg(forecasts)*3),Math.tanh(forecasts.at(-1)*5),
         Math.tanh(Math.sqrt(variance)*3),Math.tanh(Math.sqrt(P.avg(rows.map(r=>r.variance)))*3)];
      snapshots[i+1]={chosen,committed:JSON.parse(JSON.stringify(own.graph)),signals,wins};
      decisions[i+1]={wins,site:chosen.site,tree:chosen.tree,odds:q.odds};
      if(i+1===4&&stop&&stop(signals))break;
   }
 }
 return {trace,snapshots,decisions};
}
module.exports={acquire};
