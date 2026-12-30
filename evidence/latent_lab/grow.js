'use strict';
// Induce a shared causal state from labelled streams. No service or goal access.
const L=require('./latent'), C=require('./cover');
const N=6;
function run(g,w,s=0){
 let bits='';
 for(let ch of w){
  const i=N*s+Number(ch);
  bits+=g.emit[i];s=g.dest[i];
 }
 return {bits,s};
}
function program(g){
 if(!Number.isInteger(g.size)||g.size<1||g.size>32||
  [g.emit,g.dest].some((v,i)=>v.length!==N*g.size||v.some(x=>!Number.isInteger(x)||x<0||x>=(i?g.size:2))))throw Error('graph');
 const nodes=[['input']],initial=[];
 const put=(...a)=>nodes.push(a)-1;
 let state=put('constant',0);
 // One new delayed edge per inferred state bit. Binary address used only for a transition.
 for(let b=1;b<g.size;b*=2){
  const i=initial.length;initial.push(0);
  state=put('combine',state,put('affine',put('read',i),b,0));
 }
 const key=put('combine',put('affine',state,N,0),0);
 for(let j=0;j<initial.length;j++)
  put('write',j,put('gather',key,g.dest.map(s=>(s>>j)&1)));
 const out=put('gather',key,g.emit);
 return JSON.stringify({initial,nodes,out});
}
function certificate(rows){
 // At a fixed adjacent context, each history preceding it demands a
 // vector of replies to continuations ending in that context. Three
 // complete distinct vectors cannot pass through a single bit.
 const byKey=new Map();
 for(const [w,y] of rows)for(let t=1;t<w.length;t++){
  const key=w.slice(t-1,t+1);
  if(!byKey.has(key))byKey.set(key,new Map());
  const cells=byKey.get(key);
  for(let i=0;i<t;i++){
   const p=w.slice(0,i),tail=w.slice(i,t+1);
   if(!cells.has(p))cells.set(p,new Map());
   cells.get(p).set(tail,y[t]);
  }
 }
 for(let [key,cells] of byKey){
  const cols=new Map();
  for(let [prefix,r] of cells)for(let [test,val] of r){
   if(!cols.has(test))cols.set(test,new Map());
   cols.get(test).set(prefix,val);
  }
  const tests=[...cols.keys()].filter(t=>cols.get(t).size>=3);
  for(let i=0;i<tests.length;i++)for(let j=0;j<i;j++){
   let m=new Map();
   for(let [prefix,val] of cols.get(tests[i])){
    const other=cols.get(tests[j]).get(prefix);
    if(other!==undefined)m.set(val+other,prefix);
   }
   if(m.size>=3)return {key,tests:[tests[i],tests[j]],witnesses:[...m]};
  }
 }
 return null;
}
function matches(g,rows){return rows.every(([w,y])=>run(g,w).bits===y)}
function solve(rows,options={}){
 // Search partial machines. Bind an edge only when some observation
 // requires it. Pick the most visited frontier, canonicalize new states
 // in order of first binding. Never call a truncated space impossible.
 const {max=6,limit=40000,capacity=24}=options;
 const bill={visited:0,rejected:0,steps:0,completed:0,stopped:null,exhausted:[]};
 const found=[];
 for(let K=1;K<=max;K++){
  const out=new Int8Array(N*K).fill(-1),edge=new Int8Array(N*K).fill(-1);
  function visit(size){
   if(bill.visited>=limit){bill.stopped='visits';return}
   bill.visited++;
   let count=new Uint16Array(N*K),key=-1;
   for(const [w,y] of rows){
    let s=0;
    for(let t=0;t<w.length;t++){
     bill.steps++;
     let i=N*s+Number(w[t]),v=Number(y[t]);
     if(out[i]!==-1&&out[i]!==v){bill.rejected++;return}
     if(edge[i]===-1){
      if(count[i]&&count[i]>>15!==v){bill.rejected++;return}
      count[i]=(count[i]+1)|(v<<15);
      if(key===-1||(count[i]&32767)>(count[key]&32767))key=i;
      break;
     }
     s=edge[i];
    }
   }
   if(key===-1){
    bill.completed++;
    const fill=(dest,emit)=>({size,dest:Array.from(edge.slice(0,size*N),v=>v<0?dest:v),
       emit:Array.from(out.slice(0,size*N),v=>v<0?emit:v)});
    found.push(fill(0,0));
    if(found.length<capacity&&edge.slice(0,size*N).includes(-1))found.push(fill(size-1,1));
    if(found.length>=capacity)bill.stopped='capacity';
    return;
   }
   out[key]=count[key]>>15;
   for(let dst=0;dst<Math.min(K,size+1)&&!bill.stopped;dst++){
    edge[key]=dst;visit(Math.max(size,dst+1));
   }
   edge[key]=out[key]=-1;
  }
  visit(1);
  if(found.length||bill.stopped)break;
  bill.exhausted.push(K);
 }
 return {found,bill};
}
// Shortest observable disagreement after an optional mandatory prefix.
function split(g,h,prefix,bill){
 const a=run(g,prefix),b=run(h,prefix);
 if(a.bits!==b.bits)return prefix;
 const queue=[[a.s,b.s,prefix]],seen=new Set();
 for(const [s,t,p] of queue){
  if(p.length>=12||seen.has(s+':'+t))continue;
  seen.add(s+':'+t);
  for(let x=0;x<N;x++){
   bill.edges++;
   const i=N*s+x,j=N*t+x;
   if(g.emit[i]!==h.emit[j])return p+x;
   queue.push([g.dest[i],h.dest[j],p+x]);
  }
 }
 return null;
}
function probes(pop,prefixes,avoid,bill){
 const proposals=new Set();
 for(let g of pop.slice(1))for(let prefix of prefixes){
  const p=split(pop[0],g,prefix,bill);
  if(p===null)continue;
  for(let i=0;i<=avoid.size&&i<6**(12-p.length);i++){
   const w=p.length===12?p:p+i.toString(6).padStart(12-p.length,'0');
   if(!avoid.has(w)){proposals.add(w);break}
  }
 }
 let best=null;
 for(let w of proposals){
  const predictions=pop.map(g=>run(g,w).bits);
  bill.forecast+=12*pop.length;
  const counts=new Map();
  let score=0;
  for(let y of predictions){score+=counts.get(y)||0;counts.set(y,(counts.get(y)||0)+1)}
  if(!best||best.score>score)best={w,predictions,score};
 }
 return best;
}
function learn(initial,weights,ask,slots,options={}){
 const a=L.init(weights),episodes=[],searches=[],banned=new Set(options.ban||[]);
 const bill={edges:0,forecast:0,deleted:0};
 if(!Number.isInteger(slots)||slots<0||slots>32||initial.length>32)throw Error('budget');
 function add(rows){
  for(let [w,y] of rows){
   if(!/^[0-5]{12}$/.test(w)||!/^[01]{12}$/.test(y)||banned.has(w))throw Error('receipt');
   banned.add(w);
  }
  L.add(a,rows);
 }
 add(initial);
 if(!slots&&a.cells.some(c=>!c.length))throw Error('reserve');
 let population=[],synth=false;
 for(let left=slots;left>=0;left--){
  const old=L.build(a);
  // Expand only on an actual rejection by the old program language.
  if(old.failed.length&&!synth)synth=true;
  if(synth&&!population.length){
   const {found,bill:cost}=solve(a.rows,options);
   searches.push({at:a.rows.length,cost});
   if(!found.length)return {failed:'unresolved',old,episodes,searches,bill};
   population=found;
  }
  if(!left){
   if(a.cells.some(c=>!c.length))throw Error('coverage');
   const graph=synth?program(population[0]):require('./vm').compile(old);
   return {episodes,searches,old,graph,population,bill,work:a.bill,witness:certificate(a.rows)};
  }
  const seen=new Set(a.cells.flatMap((c,i)=>c.length?[i]:[]));
  const {forced,due}=C.permit(N,seen,left);
  const q=synth&&!options.silent?probes(population,forced?due.map(t=>t.w):[''],banned,bill):null;
  const fallback=q?null:C.decision(a,left,banned,12,options.silent?'silent':'active');
  const w=q?q.w:fallback.w;
  const predictions=q?q.predictions:population.map(g=>run(g,w).bits);
  const receipt=JSON.stringify({w,forced,probed:!!q,old,fallback,population,predictions});
  const y=ask(w,receipt);
  add([[w,y]]);
  episodes.push([JSON.parse(receipt),y]);
  const keep=population.filter((g,i)=>predictions[i]===y);
  bill.deleted+=population.length-keep.length;
  population=keep;
 }
}
module.exports={solve,run,learn,certificate,program,split,matches};
