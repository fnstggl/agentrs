'use strict';
const C=require('./compress'),F=require('./fork');
const {Episode,controls}=require('./live'),{compile,run,blank}=require('./editor');
const priority=require('./priority.json').w;
function snapshot(g,b){return {raw:compile(g),work:{...b},size:g.size}}
function rivals(rows){
 const results={},solved=[];
 const modes=['cold','reverse','simple','last','sort','length'];
 for(let name of modes){
  const t=process.cpuUsage(),b=C.meter();
  const tape=rows.slice();
  if(name==='reverse')tape.reverse();
  if(name==='sort')tape.sort(([u],[v])=>Number(u)-Number(v));
  if(name==='length')tape.sort((a,b)=>new Set(b[0]).size-new Set(a[0]).size);
  const old=name==='last'?C.infer(tape.slice(0,-1),null,b):null;
  const g=C.infer(tape,old,b,name==='simple'?'first':'evidence');
  results[name]={...snapshot(g,b),cpu:process.cpuUsage(t)};
  solved.push(g);
 }
 // Select the program closest to the empirical forecast distribution
 // across cold restarts on fixed independent unlabeled probes.
 const votes=solved.map(()=>0);
 for(let i=0;i<64;i++){
  const w=Array.from({length:12},(_,j)=>Math.floor(((i+1)*(j+1)*0.61803398875%1)*6)).join('');
  const p=solved.map(g=>run(g,w));
  for(let j=0;j<12;j++){
   let ones=0;for(let s of p)ones+=+s[j];
   for(let l=0;l<p.length;l++)votes[l]+=p[l][j]==='1'?ones:p.length-ones;
  }
 }
 results.pooled={raw:compile(solved[votes.indexOf(Math.max(...votes))]),votes};
 const t=process.cpuUsage();
 for(let [name,a] of Object.entries(controls(rows)))results['old_'+name]=a;
 results.old_cold.groupCPU=process.cpuUsage(t);
 return results;
}
function solve({mode,first,spares},buy,late){
 const start=process.cpuUsage(),rows=first.slice(),avoided=new Set([...spares,...rows.map(x=>x[0])]);
 const bill=F.meter(),b=C.meter(),proofs=[],log=[];
 const weights=mode==='short'?blank().map((_,i)=>i===11?-1:0):mode==='first'?blank():priority;
 let g=C.infer(rows,null,b),frozen=g;
 const ordinary=mode==='ordinary'?new Episode(first,spares,true):null;
 const imagined=first.slice();
 for(let i=0;i<8;i++){
  let event;
  if(ordinary){
   event=JSON.parse(ordinary.propose());
  }else{
   const blind=mode==='blind';
   const proposed=mode==='passive'?null:F.request(blind?frozen:g,blind?imagined:rows,avoided,weights,bill);
   const w=proposed?.offer.w||spares[i];
   event=proposed?.offer||{w,predictions:[run(blind?frozen:g,w)],at:null};
   if(blind)imagined.push([w,event.predictions[0]]);
  }
  const w=event.w;
  avoided.add(w);
  const y=buy(event);
  if(ordinary)ordinary.observe(y);
  const proof=event.at!=null&&mode!=='blind'?C.certificate(g,rows,event,y):null;
  if(proof)proofs.push(proof);
  rows.push([w,y]);
  const prev=g;
  g=C.infer(rows,g,b);
  for(let q of proofs)C.verify(g,q);
  log.push({...event,y,proof,from:prev.size,to:g.size});
 }
 const lock={...snapshot(g,b),cut:compile(g,'cut'),sham:compile(g,'sham'),restore:compile(JSON.parse(JSON.stringify(g)))};
 for(let proof of proofs.slice().reverse()){
  const damage=C.sever(g,proof);
  if(damage){lock.target=damage.raw;lock.key=damage.key;lock.proof=proof;break}
 }
 const cpu16=process.cpuUsage(start);
 const extra=late(lock);
 const t=process.cpuUsage();
 const updated=C.infer(rows.concat(extra),g,b);
 for(let q of proofs)C.verify(updated,q);
 const result={mode,log,lock,bill,ordinary:ordinary?{editor:ordinary.m.work,plan:ordinary.planBill}:null,
  cpu16,cpuExtra:process.cpuUsage(t),revised:snapshot(updated,b)};
 if(mode==='primary'){
  const clock=process.cpuUsage();
  result.base=rivals(rows);result.fresh=rivals(rows.concat(extra));
  result.controlCPU=process.cpuUsage(clock);
 }
 return result;
}
module.exports={solve};
