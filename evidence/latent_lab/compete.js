'use strict';
const L=require('./latent'),C=require('./cover'),G=require('./grow'),V=require('./vm');
const N=6,capacity=64,options={capacity,limit:80000,max:6};
// Compare logical representation bits, without charging interpreter overhead.
// Each local edit holds a six-bit address, twelve transitions bits and polarity.
function lock(old,pop){
 const local=(old.failed.length||6+9*old.edits.length>256)?Infinity:42+19*old.edits.length;
 const shared=pop.length?6*pop[0].size*(1+Math.ceil(Math.log2(pop[0].size))):Infinity;
 if(local===Infinity&&shared===Infinity)return null;
 return shared<local?{type:'shared',raw:G.program(pop[0])}:{type:'local',raw:V.compile(old)};
}
function union(pop,fresh){
 const all=new Map();
 for(let g of pop.concat(fresh))all.set(JSON.stringify(g),g);
 return [...all.values()].sort((a,b)=>a.size-b.size).slice(0,capacity);
}
function visited(g,rows){
 const known=new Set();
 for(let [w] of rows){
  let s=0;
  for(let c of w){const i=N*s+(+c);known.add(i);s=g.dest[i]}
 }
 return known;
}
function design(pop,rows,banned,reserve,bill){
 const seen=pop.map(g=>visited(g,rows)),m=pop.length;
 const open={w:'',s:pop.map(()=>0),p:pop.map(()=>0),nov:pop.map(()=>0n),
  novelty:0,spread:0,split:0};
 function extend(q,x){
  const s=[],p=[],nov=[],count=new Map();
  let novelty=q.novelty,positive=0,ties=0;
  bill.steps+=m;
  for(let j=0;j<m;j++){
   const g=pop[j],i=q.s[j]*N+x,bit=g.emit[i],flag=1n<<BigInt(i);
   if(!seen[j].has(i)&&!(q.nov[j]&flag))novelty++;
   s.push(g.dest[i]);nov.push(q.nov[j]|flag);positive+=bit;
   const code=2*q.p[j]+bit;
   p.push(code);
   const prev=count.get(code)||0;ties+=prev;count.set(code,prev+1);
  }
  return {w:q.w+x,s,p,nov,novelty,spread:q.spread+positive*(m-positive),split:m*(m-1)/2-ties};
 }
 // Whole-string partition first. Multiple observations and unseen transitions
 // break ties. Keep different destinations even if outputs agree so far.
 const value=q=>20*q.split+q.spread+2*q.novelty*m;
 const compare=(a,b)=>value(b)-value(a)||Number(a.w)-Number(b.w);
 let beam=reserve.forced?reserve.due.map(t=>[...t.w].reduce((q,c)=>extend(q,+c),open)):[open];
 while(beam[0].w.length<12){
  let pool=[];
  for(let q of beam)for(let x=0;x<N;x++)if(!banned.has(q.w+x))pool.push(extend(q,x));
  pool.sort(compare);
  const distinct=new Map(),other=[];
  for(let q of pool){
   const key=q.s.join(',');
   if(!distinct.has(key))distinct.set(key,q);else other.push(q);
  }
  beam=[...distinct.values(),...other].slice(0,32);
  bill.discarded+=pool.length-beam.length;
 }
 const q=beam.sort(compare)[0];
 return {w:q.w,split:q.split,spread:q.spread,novelty:q.novelty};
}
function study(initial,weights,ask,silent=false,ban=[]){
 const a=L.init(weights),avoid=new Set([...initial.map(t=>t[0]),...ban]),log=[],search=[];
 const bill={steps:0,discarded:0,rejected:0,retained:0};
 L.add(a,initial);
 let pop=[];
 for(let left=8;left>=0;left--){
  const old=L.build(a);
  if(old.edits.length||old.failed.length){
   if(pop.length<capacity/2||!left){
    const {found,bill:work}=G.solve(a.rows,options);
    search.push({at:a.rows.length,found:found.length,work});
    pop=union(pop,found);
   }
  }
  const current=lock(old,pop);
  if(!left){
   if(a.cells.some(c=>!c.length))throw Error('unfunded');
   return {log,search,bill,work:a.bill,old,lock:current,g:current?.type==='shared'?pop[0]:null};
  }
  const known=new Set(a.cells.flatMap((c,i)=>c.length?[i]:[]));
  const reserve=C.permit(N,known,left);
  const plan=pop.length&&!silent?design(pop,a.rows,avoid,reserve,bill):null;
  const other=plan?null:C.decision(a,left,avoid,12,silent?'silent':'active');
  const w=(plan||other).w,predictions=pop.map(g=>G.run(g,w).bits);
  if(avoid.has(w))throw Error('duplicate');
  const msg=JSON.stringify({w,plan,other,old,pop,predictions});
  const y=ask(w,msg);
  if(!/^[01]{12}$/.test(y))throw Error('invalid response');
  log.push([JSON.parse(msg),y]);
  const keep=pop.filter((g,i)=>predictions[i]===y);
  bill.rejected+=pop.length-keep.length;bill.retained+=keep.length;
  pop=keep;
  L.add(a,[[w,y]]);avoid.add(w);
 }
}
module.exports={design,study,options,lock};
