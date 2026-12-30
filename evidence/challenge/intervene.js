'use strict';
const {Counter,walk,fromModel}=require('./counter');
const {compile}=require('../hidden/solver');
// One bounded intervention on an existing graph. A failed forecast
// from both programs is not evidence in favor of either.
function investigate(model,rows,{width,fuel,pay,capacity=4096}){
 const {m,dest}=fromModel(model);
 const pool=new Counter(m,capacity);
 pool.add(rows);
 const {status,best}=pool.challenge(dest,width,fuel);
 if(!best)return {status,action:status==='complete'?'no supported split':'unresolved',bill:pool.bill};
 const w=best.w.padEnd(width,'0');
 if(rows.some(r=>r[0]===w))throw Error('duplicate');
 const forecasts=[walk(m,dest,w),walk(m,best.dest,w)];
 const message=JSON.stringify({w,diagnosticLength:best.w.length,forecasts,variants:[dest,best.dest]});
 const answer=pay(w,message);
 if(!/^[01]+$/.test(answer)||answer.length!==width)throw Error('response');
 pool.add([[w,answer]]);
 const after=pool.extend(fuel);
 const chosen=forecasts.indexOf(answer);
 const offer=JSON.parse(message);
 const log={status,after,action:'purchase',offer,answer,bill:pool.bill};
 if(chosen<0)return {...log,action:'reopen'};
 const next=offer.variants[chosen];
 const graph={...model,edge:next.map((v,i)=>2*v+m.emit[i])};
 return {...log,chosen,graph,raw:compile(graph)};
}
module.exports={investigate};
