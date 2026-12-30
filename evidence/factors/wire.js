'use strict';
// Infer a state update's parents. The candidates are one prior state
// coordinate and a new delayed output. No transition-specific template.
const {bind}=require('./search'),{design}=require('../latent_lab/compete');
const {run}=require('../latent_lab/grow');
function fit(module,init,rows,bill){
 const {d,table}=module,m=2*d;
 const seen=new Int8Array(6*m).fill(-1);
 for(let [w,y] of rows){
  let b=init,q=0;
  for(let j=0;j<w.length;j++){
   const x=+w[j],next=+y[j],key=x*m+2*q+b;
   bill.steps++;
   if(seen[key]>=0&&seen[key]!==next){bill.rejected++;return null}
   seen[key]=next;
   q=table[6*q+x];b=next;
  }
 }
 const rules=[];let cost=0;
 for(let x=0;x<6;x++){
  const opts=[];
  for(let mask of [0,1,2,3]){
   const width=(mask&1?2:1)*(mask&2?d:1);
   const col=Array(width).fill(-1);
   let ok=true;
   for(let a=0;a<m;a++){
    bill.checked++;
    let v=seen[x*m+a];
    if(v<0)continue;
    let key=address(mask,a>>1,a&1);
    if(col[key]>=0&&col[key]!==v){ok=false;break}
    col[key]=v;
   }
   if(ok)opts.push({mask,col});
  }
  const best=opts[0];
  rules.push(best);
  cost+=best.col.length;
 }
 return {module,init,rules,cost,assumed:0};
}
function address(mask,q,b){return (mask&2?q:0)*(mask&1?2:1)+(mask&1?b:0)}
function guess(a,k){
 const r=a.rules[k];
 return r.col.map(y=>y===-1?a.assumed:y);
}
function machine(a){
 const {d,table}=a.module;
 const emit=[],dest=[];
 for(let s=0;s<2*d;s++)for(let x=0;x<6;x++){
  const q=s>>1,b=(s&1)^a.init;
  const y=guess(a,x)[address(a.rules[x].mask,q,b)];
  emit.push(y);dest.push(2*table[6*q+x]+(y^a.init));
 }
 return {size:2*d,emit,dest};
}
function compile(a,arm='live'){
 const {module,rules}=a;
 const nodes=[['input'],['constant',0]],initial=[];
 const add=(...op)=>nodes.push(op)-1;
 const hasQ=rules.some(r=>r.mask&2),hasB=rules.some(r=>r.mask&1);
 let q=1,b=1;
 if(hasQ){
  initial.push(0);q=add('read',0);
  const at=add('combine',add('affine',q,6,0),0);
  add('write',0,add('gather',at,module.table));
  if(arm==='cut')q=1;
  if(arm==='sham')q=add('combine',q,1);
 }
 if(hasB){b=add('read',initial.length);initial.push(a.init)}
 let out=1;
 for(let x=0;x<6;x++){
  const {mask}=rules[x];
  const addr=mask===3?add('combine',add('affine',q,2,0),b):mask===2?q:mask===1?b:1;
  const val=add('gather',addr,guess(a,x));
  out=add('select',add('compare',0,add('constant',x)),val,out);
 }
 if(hasB)add('write',initial.length-1,out);
 return JSON.stringify({initial,nodes,out});
}
function candidates(bank){
 return bind(bank).flatMap(m=>[0,1].map(b=>({module:m,init:b})));
}
function update(previous,rows,bill){
 const accepted=[];
 for(let {module,init} of previous){
  const model=fit(module,init,rows,bill);
  if(model)accepted.push(model);
 }
 return accepted.sort((a,b)=>a.cost-b.cost||a.module.table.join('').localeCompare(b.module.table.join(''))||a.init-b.init);
}
const meter=()=>({rejected:0,steps:0,checked:0,discarded:0});
function restart(bank,rows){
 const bill=meter(),c=update(candidates(bank),rows,bill);
 return {raw:c.length?compile(c[0]):null,count:c.length,bill};
}
function live(bank,first,reserved,ask){
 const rows=first.slice(),search=meter(),planner=meter(),avoid=new Set([...reserved,...first.map(t=>t[0])]);
 let c=update(candidates(bank),rows,search);
 const eight=c.length?compile(c[0]):null,log=[];
 for(let turn=0;turn<8;turn++){
  const offered=c.slice(0,16),models=[...offered,...offered.filter(a=>a.rules.some(r=>r.col.includes(-1))).map(a=>({...a,assumed:1}))];
  const pop=models.map(machine);
  const designInfo=pop.length?design(pop,rows,avoid,{forced:false},planner):null;
  const w=designInfo?designInfo.w:reserved[turn];
  const predictions=pop.map(g=>run(g,w).bits);
  const event={w,predictions,designInfo,count:c.length};
  const y=ask(w,JSON.stringify(event));
  rows.push([w,y]);avoid.add(w);
  log.push({...event,y});
  c=update(c,rows,search);
 }
 const a=c[0];
 const raw={eight,live:a?compile(a):null};
 if(a){
  raw.cut=compile(a,'cut');raw.sham=compile(a,'sham');raw.restore=compile(JSON.parse(JSON.stringify(a)));
 }
 return {raw,rows,log,search,planner,count:c.length};
}
module.exports={fit,meter,machine,compile,restart,live};
