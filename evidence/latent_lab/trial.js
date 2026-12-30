'use strict';
const L=require('./latent'),H=require('./host'),V=require('./vm');
const modes=['live','missing','passive','frozen','uniform'];
function fit(data,weights){
 const s=L.init(weights);L.add(s,data);
 return [L.build(s),s.bill];
}
function investigate(initial,ask,tape,weights,mode){
 const a=L.init(weights);
 L.add(a,initial);
 const seed=L.init(weights);
 if(mode==='frozen')L.add(seed,initial);
 const used=new Set(tape), log=[];
 for(let turn=0;turn<8;turn++){
  const source=mode==='frozen'?seed:a;
  const before=L.build(source);
  let event=mode==='passive'?null:L.choose(source,before,mode,used);
  if(!event||!event.score){
   const w=tape[turn+8];
   event={w,score:0,before:L.predict(before,w),alternatives:[],
    oldConsistent:!before.edits.length&&!before.failed.length};
  }
  used.add(event.w);
  const forecast=JSON.stringify({...event,model:before});
  // This is the only call to the paid host at this decision.
  const y=ask(event.w,forecast);
  log.push([JSON.parse(forecast),y]);
  L.add(a,[[event.w,y]]);
 }
 const lock=L.build(a);
 return {log,lock,bill:{main:a.bill,frozen:seed.bill}};
}
function casefile(block,k,trained){
 const f=H.service(block,k),tape=H.tape(block);
 const initial=tape.slice(0,8).map(w=>[w,f(w)]);
 const arms={};
 for(let mode of modes){
  const weights=mode==='uniform'?trained.map(()=>1):trained;
  const attempts=[];
  let calls=0;
  function ask(w,forecast){
   const proposal=JSON.parse(forecast);
   if(proposal.w!==w||++calls>8||w.length!==12||!/^[0-5]+$/.test(w))throw Error('cap');
   attempts.push(forecast);
   return f(w);
  }
  const rec=investigate(initial,ask,tape,weights,mode);
  if(calls!==8||rec.log.some(([event],i)=>JSON.stringify(event)!==attempts[i]))throw Error('message');
  arms[mode]=rec;
 }
 const late=tape.slice(16).map(w=>[w,f(w)]);
 const data=initial.concat(arms.live.log.map(([e,y])=>[e.w,y]),late);
 const [cold16,b16]=fit(data.slice(0,16).reverse(),trained);
 const [cold32,b32]=fit(data.slice().reverse(),trained);
 const [revised,bFull]=fit(data,trained);
 if(JSON.stringify(cold16)!==JSON.stringify(arms.live.lock)||JSON.stringify(cold32)!==JSON.stringify(revised))throw Error('order sensitivity');
 return {block,k,initial,arms,late,cold16,cold32,revised,b16,b32,bFull};
}
function report(r){
 const {block,k,initial,arms,late}=r;
 const rows=a=>initial.concat(a.log.map(([e,y])=>[e.w,y]),late);
 const d=rows(arms.live),lock=arms.live.lock;
 const models=Object.fromEntries(modes.map(m=>[m,arms[m].lock]));
 const hits=[];
 for(let [turn,[e,y]] of arms.live.log.entries()){
  if(!e.oldConsistent)continue;
  for(let alt of e.alternatives){
   if(alt.pred[alt.t]===y[alt.t]&&alt.pred[alt.t]!==e.before[alt.t]){
    hits.push({turn,key:alt.k,at:alt.t,exact:alt.pred===y,survived:lock.edits.some(([a])=>a===alt.k)});
   }
  }
 }
 const hit=hits[0];
 const cutKey=hit?.key??lock.edits[0]?.[0]??null;
 models.cut={...lock,edits:lock.edits.filter(([k])=>k!==cutKey)};
 models.sham={...lock,edits:lock.edits.slice().reverse()};
 models.restore=JSON.parse(JSON.stringify(lock));
 const raw=Object.fromEntries(Object.entries(models).map(([m,g])=>[m,V.compile(g)]));
 const W=H.goals(block);
 const f=H.service(block,k);
 const held=W.map(w=>[w,f(w)]);
 const grades={};
 for(const n of [16,32]){
  const scores=grades[n]={};
  for(let [name,m] of Object.entries({...models,cold:n===16?r.cold16:r.cold32,updated:n===16?lock:r.revised})){
   const data=rows(arms[name]||arms.live).slice(0,n);
   const G=raw[name]||V.compile(m);
   const obj=V.refit(G,data);
   for(let [w] of data.concat(held)){
    const seq=L.predict(m,w), z=obj.predict(w);
    if(z!==[...seq].map(b=>obj.head[+b]).join(''))throw Error('VM disagreement');
   }
   scores[name]={...H.score(obj.predict,held),head:obj.head,states:m.edits.length};
  }
  const expert=H.expert(d.slice(0,n));
  scores.library={...H.score(expert.predict,held),work:expert.bill};
  for(let order of [1,2])scores['order'+order]=H.score(H.history(d.slice(0,n),order).predict,held);
  for(let label of ['sham','restore'])if(JSON.stringify(scores.live)!==JSON.stringify(scores[label]))throw Error('sham');
 }
 return {block,k,hits,cutKey,oldLoss:H.history(initial,1).loss,
  strict:!!(hit?.exact&&hit.survived&&[16,32].every(n=>grades[n].live.whole>grades[n].cut.whole)),
  unsupported:lock.failed,raw:raw.live,grades};
}
module.exports={modes,fit,investigate,casefile,report};
