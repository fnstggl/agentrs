'use strict';
const S=require('./solver'),{Refine}=require('./refine');
const {design}=require('../latent_lab/compete'),{run,program}=require('../latent_lab/grow');
const wire=require('../factors/wire'),{Frontier}=require('../latent_lab/frontier');
const hash=v=>require('node:crypto').createHash('sha256').update(JSON.stringify(v)).digest('hex');

function fill(m,alt){
 const g=S.machine(m,alt),edge=[];
 for(let i=0;i<m.edge.length;i++){
  const a=Math.floor(i/m.k),j=6*(Math.floor(a/6)*m.k+i%m.k)+a%6;
  edge.push(2*(g.dest[j]%m.k)+g.emit[j]);
 }
 return {mod:m.mod,k:m.k,edge};
}
function merge(old,fresh){
 const models=fresh.slice(0,16);
 const all=[...old,...models.map(m=>fill(m,0)),...models.map(m=>fill(m,1))];
 const set=new Map();
 for(let m of all)set.set(JSON.stringify(m),m);
 return [...set.values()].sort((a,b)=>a.k-b.k).slice(0,32);
}
function exportOne(m){return m?S.compile(m):null}
function study(bank,initial,spares,ask,active=true){
 const pool=new Refine(bank),planner={steps:0,discarded:0},log=[];
 const avoid=new Set([...initial.map(r=>r[0]),...spares]);
 let live=[],chunk=initial;
 for(let i=0;i<=8;i++){
  const {fits}=pool.add(chunk);
  const prior=live.length;
  live=merge(live,fits);
  if(i===8)break;
  const models=live.map(m=>S.machine(m));
  const plan=active&&live.length?design(models,pool.rows,avoid,{forced:false},planner):null;
  const w=plan?plan.w:spares[i];
  const predictions=models.map(g=>run(g,w).bits);
  const message=JSON.stringify({w,plan,models:hash(live),predictions,prior,fits:fits.length});
  const y=ask(w,message);
  chunk=[[w,y]];avoid.add(w);
  live=live.filter((m,i)=>predictions[i]===y);
  log.push({...JSON.parse(message),y,survive:live.length});
 }
 const m=live[0],raw={live:exportOne(m)};
 if(m){
  raw.cut=S.compile(m,'cut');raw.sham=S.compile(m,'sham');
  raw.restore=S.compile(JSON.parse(JSON.stringify(m)));
 }
 return {raw,log,planner,bill:{...pool.bill},pool,live};
}
function revise(s,late){
 const {fits}=s.pool.add(late);
 const ok=s.live.filter(m=>late.every(([w,y])=>run(S.machine(m),w).bits===y));
 return {raw:exportOne(merge(ok,fits)[0]),bill:s.pool.bill};
}
function nongrowing(bank,rows){
 const lib=new Refine(bank).lib;
 let best=null,loss=Infinity;
 for(const mod of lib){
  const a=mod.table.map(()=>[0,0]);
  for(let [w,y] of rows){
   let q=0;
   for(let j=0;j<w.length;j++){
    const key=q*6+(+w[j]);a[key][+y[j]]++;q=mod.table[key];
   }
  }
  const err=a.reduce((s,[u,v])=>s+Math.min(u,v),0);
  if(err<loss){
   best={mod,k:1,edge:a.map(([u,v])=>+(v>u))};loss=err;
  }
 }
 return {loss,raw:exportOne(best),steps:lib.length*rows.length*12};
}
function flat(rows){
 const f=new Frontier(6,15);f.add(rows);
 const status=f.advance(200000,1);
 const g=f.programs(1)[0];
 return {raw:g?program(g):null,status,bill:f.work};
}
function controls(bank,rows){
 const out={};
 for(let name of ['cold','reverse','wider','fixed','flat','visible']){
  const start=process.cpuUsage();
  if(name==='fixed')out[name]=nongrowing(bank,rows);
  else if(name==='flat')out[name]=flat(rows);
  else if(name==='visible')out[name]=wire.restart(bank,rows);
  else{
   const pool=new Refine(bank,name==='wider'?512:128);
   const {fits}=pool.add(name==='reverse'?rows.slice().reverse():rows);
   out[name]={raw:exportOne(fits[0]),count:fits.length,bill:pool.bill};
  }
  out[name].cpu=process.cpuUsage(start);
 }
 return out;
}
module.exports={study,revise,controls,hash};
