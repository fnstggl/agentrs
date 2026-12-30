'use strict';
// A bounded fallback schedule. Each transition has a unique displacement.
// For each displacement the sources, over all starts, form a permutation.
const L=require('./latent');
const valid=(s,n)=>typeof s==='string'&&s.length>0&&[...s].every(c=>c>='0'&&c<String(n));
function addresses(w,n){
 if(!valid(w,n))throw Error('symbol');
 return Array.from(w,(c,i)=>(i?+w[i-1]:n)*n+(+c));
}
function walks(n){
 if(!Number.isInteger(n)||n<2||n>9)throw Error('alphabet');
 return Array.from({length:n},(_,x)=>{
  let s=''+x;
  for(let j=0;j<n;j++){x=(x+j)%n;s+=x}
  return s;
 });
}
function reserve(n,known){
 return walks(n).map(w=>({w,owed:addresses(w,n).filter(k=>!known.has(k))}))
  .filter(t=>t.owed.length).sort((a,b)=>b.owed.length-a.owed.length||Number(a.w)-Number(b.w));
}
function permit(n,known,remaining){
 if(!Number.isInteger(remaining)||remaining<1)throw Error('budget');
 const due=reserve(n,known);
 if(due.length>remaining)throw Error('unfunded reserve');
 // Only traverse an unconstrained beam on slack turns.
 return {due,forced:due.length===remaining};
}
function role(k,item){
 const a=Math.floor(k/6),b=k%6,g=item>>1,t=x=>(g>>>(x*2))&3;
 const counts=[0,0,0,0];
 for(let x=0;x<6;x++)if(x!==a&&x!==b)counts[t(x)]++;
 return (a===b?'s':'d')+t(a)+t(b)+counts.join('');
}
const roles=new Map(L.groups.map((name,i)=>[name,i]));
function rivals(a,model,bill){
 return a.cells.map((cell,k)=>{
  if(k>=36||!cell.length||cell.some(z=>z[1]!==cell[0][1]))return [];
  const candidates=new Map();
  for(let v of a.lists[k]){
   bill.ranked++;
   if(!((v>>1)&0x555))continue; // zero state is absorbing
   let key=roles.get(role(k,v));
   if(!candidates.has(key)){
    const points=Math.round(1024*a.weights[key]);
    if(!Number.isSafeInteger(points)||points<0)throw Error('prior');
    candidates.set(key,{v,points});
   }
  }
  return [...candidates.values()].sort((x,y)=>y.points-x.points||x.v-y.v).slice(0,4);
 });
}
function decision(a,remaining,banned=new Set(),width=32,mode='active'){
 const known=new Set(a.cells.flatMap((c,i)=>c.length?[i]:[]));
 const {due,forced}=permit(6,known,remaining);
 if(!Number.isInteger(width)||width<1)throw Error('width');
 const model=L.build(a),bill={expanded:0,ranked:0,steps:0,discarded:0};
 const R=mode==='active'?rivals(a,model,bill):a.cells.map(()=>[]);
 function extend(q,x){
  bill.expanded++;
  const d=q.w.length, k=(d?+q.w.at(-1):6)*6+x;
  const t={...q,w:q.w+x};
  if(q.seen.includes(k))return t;
  if(!known.has(k))return {...t,seen:q.seen.concat(k),score:q.score+1024};
  let best=null,gain=0;
  for(let alt of R[k]){
   let s=0;
   for(let i=0;i<d-1;i++){s=L.step(alt.v>>1,+q.w[i],s);bill.steps++}
   if((s^(alt.v&1))!==model.bases[k]){
    best??=alt;gain+=alt.points;
   }
  }
  if(!best)return t;
  const score=q.score+1024+gain;
  if(!Number.isSafeInteger(score))throw Error('score');
  return {...t,score,seen:q.seen.concat(k),trials:[...q.trials,[k,d,best.v]]};
 }
 const empty={w:'',score:0,seen:[],trials:[]};
 const avoid=new Set([...banned,...a.rows.map(([w])=>w)]);
 // Reject forbidden prefixes only if every possible completion is forbidden.
 const counts=new Map();
 for(let w of avoid)if(w.length===12&&valid(w,6))for(let i=1;i<=12;i++){
  let p=w.slice(0,i);counts.set(p,(counts.get(p)||0)+1);
 }
 const legal=w=>(counts.get(w)||0)<6**(12-w.length);
 let beam=forced?due.filter(t=>legal(t.w)).map(t=>[...t.w].reduce((q,x)=>extend(q,+x),empty)):[empty];
 if(!beam.length)throw Error('no legal cover');
 while(beam[0].w.length<12){
  const next=[];
  for(let q of beam)for(let x=0;x<6;x++)if(legal(q.w+x))next.push(extend(q,x));
  next.sort((x,y)=>y.score-x.score||(x.w<y.w?-1:1));
  bill.discarded+=Math.max(0,next.length-width);
  beam=next.slice(0,width);
  if(!beam.length)throw Error('no legal experiment');
 }
 const {w,score,trials}=beam[0],before=L.predict(model,w);
 const after=reserve(6,new Set([...known,...addresses(w,6)])).length;
 if(after>=remaining)throw Error('coverage invariant');
 const alternatives=trials.map(([k,t,v])=>{
  const pred=L.predict({...model,edits:[...model.edits,[k,v]]},w);
  if(before[t]===pred[t])throw Error('dissent');
  return {k,t,v,pred};
 });
 return {model,w,before,alternatives,score,forced,debt:due.length,after,bill};
}
function run(initial,weights,ask,slots,avoid=new Set(),width=32,mode='active'){
 const a=L.init(weights),log=[];
 L.add(a,initial);
 const missing=()=>a.cells.filter(c=>!c.length).length;
 if(!Number.isInteger(slots)||slots<0)throw Error('budget');
 if(slots===0&&missing())throw Error('unfunded reserve');
 if([...avoid].length+slots+initial.length>=6**5)throw Error('too many exclusions');
 for(let left=slots;left;left--){
  const event=decision(a,left,avoid,width,mode);
  const saved=JSON.stringify(event);
  const y=ask(event.w,saved);
  if(typeof y!=='string'||!/^[01]{12}$/.test(y))throw Error('measurement');
  log.push([JSON.parse(saved),y]);
  L.add(a,[[event.w,y]]);
 }
 if(missing())throw Error('missing');
 return {log,lock:L.build(a),bill:a.bill};
}
module.exports={addresses,walks,reserve,permit,decision,run};
