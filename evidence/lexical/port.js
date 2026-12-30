'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const {Episode,controls}=require('./live'),{Reopen,request,meter}=require('./fork');
const {Editor,compile,blank,run}=require('./editor');
const weights=require('./priority.json').w;
function read(){
 let line='',b=Buffer.alloc(1);
 while(fs.readSync(0,b,0,1,null)){
  if(b[0]===10)return JSON.parse(line);
  line+=String.fromCharCode(b[0]);
 }
 throw Error('unexpected end');
}
const send=o=>fs.writeSync(1,JSON.stringify(o)+'\n');
function commit(g){
 return {raw:g?compile(g):null,size:g?.size||0,cut:g?compile(g,'cut'):null,
  sham:g?compile(g,'sham'):null,restore:g?compile(JSON.parse(JSON.stringify(g))):null};
}
function fork(mode,first,spares,buy){
 const order=mode==='first'?blank():mode==='short'?blank().map((_,i)=>i===11?-1:0):weights;
 const a=new Reopen(blank(),first,spares,order);
 const blind=mode==='blind'?new Editor(blank()):null;
 const log=[];let last=null;
 if(blind)blind.add(first);
 for(let j=0;j<8;j++){
  const action=a.propose(2000),p=a.pending,info=p?JSON.parse(action.commit):null;
  const w=info?info.w:spares[j],predictions=info?info.predictions:[];
  const event={w,predictions,status:action.status,at:info?.at??null,
   e:info?.e??null,f:info?.f??null,work:{...a.m.work}};
  if(blind)blind.advance(2000,16);
  const y=buy(event);
  let choice=null;
  if(p){
   choice=a.observe(blind?predictions[0]:y);
   if(choice===1)last={parent:p.g,e:info.e};
   if(choice<0)last=null;
  }else if(!blind){
   a.m.add([[w,y]]);a.saved=null;last=null;
  }
  if(blind)blind.add([[w,y]]);
  log.push({...event,y,choice});
 }
 const m=blind||a.m;
 let status,g;
 if(blind){status=m.advance(8000,16);g=m.view()[0]?.g}
 else ({status,g}=a.export(8000));
 const lock={...commit(g),status,work:{...m.work}};
 if(last&&!blind&&g){
  const cut=JSON.parse(JSON.stringify(g));
  assert.equal(g.dest[last.e],g.size-1);
  cut.dest[last.e]=last.parent.dest[last.e];
  lock.edge=last.e;lock.target=compile(cut);lock.parent=compile(last.parent);
 }
 return {m,log,lock,bill:a.cost,imagined:blind?a.m.work:null};
}
function lastStep(rows){
 const m=new Editor(blank());m.add(rows.slice(0,-1));
 m.advance(16000,16);const g=m.view()[0]?.g;
 const [w,y]=rows.at(-1),cost=meter();
 let alt=null;
 if(g){
  const {propose}=require('./fork');
  const choices=propose(g,m.rows,cost);
  const rank=t=>t.phi.reduce((s,x,i)=>s+x*weights[i],0);
  // Rebuild then use the actual purchase, even if this solver
  // would have asked for something different.
  if(run(g,w)===y)alt=g;
  else for(let q of choices.sort((x,y)=>rank(y)-rank(x))){
   cost.forecasts+=w.length;
   if(run(q.alt,w)===y){alt=q.alt;break}
  }
 }
 m.add([[w,y]]);const status=m.advance(8000,16),out=alt||m.view()[0]?.g;
 return {raw:out?compile(out):null,status,work:m.work,cost};
}
function solve({mode,first,spares},buy,late){
 const start=process.cpuUsage();
 let s;
 if(['ordinary','passive'].includes(mode)){
  const a=new Episode(first,spares,mode==='ordinary');
  for(let i=0;i<8;i++)a.observe(buy(JSON.parse(a.propose())));
  s={m:a.m,log:a.log,lock:a.lock(),bill:a.planBill};
 }else s=fork(mode,first,spares,buy);
 const {m,log,lock,bill,imagined}=s;
 const cpu16=process.cpuUsage(start);
 const later=late(lock);
 const t=process.cpuUsage();
 m.add(later);const status=m.advance(8000,16),g=m.view()[0]?.g;
 const cpuExtra=process.cpuUsage(t);
 const revised={status,raw:g?compile(g):null,work:m.work};
 const result={mode,log,lock,bill,imagined,cpu16,cpuExtra,revised};
 if(mode==='primary'){
  const rows=m.rows.slice(0,16),clock=process.cpuUsage();
  result.base=controls(rows);result.base.last=lastStep(rows);
  result.fresh=controls(m.rows);
  result.controlCPU=process.cpuUsage(clock);
 }
 return result;
}
if(require.main===module){
 const config=read();
 const result=solve(config,event=>{send({event});return read()},lock=>{send({lock});return read()});
 send({result});
}
module.exports={solve};
