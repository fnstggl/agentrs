'use strict';
const {run,compile,score,Editor}=require('./editor');
// A state is a claim that all histories routed to it have the same
// future. Challenge the claim by isolating one incoming transition.
// Projecting the new state onto the old one recovers the old dynamics.
function propose(g,rows,b){
 const n=6*g.size;
 const counts=Array(n).fill(0),arrive=Array(g.size).fill(0);
 const pairs=new Map(),access=Array(n).fill(null);
 for(let [w,y] of rows){
  let s=0,prev=-1;
  for(let j=0;j<w.length;j++){
   const e=6*s+(+w[j]);b.scans++;
   if(g.emit[e]!==+y[j])throw Error('stale');
   if(!access[e]||access[e].length>j+1)access[e]=w.slice(0,j+1);
   counts[e]++;arrive[s]++;
   if(j)pairs.set(prev*n+e,(pairs.get(prev*n+e)||0)+1);
   prev=e;s=g.dest[e];
  }
 }
 const options=[];
 for(let e=0;e<n;e++){
  if(!access[e])continue;
  const q=g.dest[e],z=g.size;
  for(let x=0;x<6;x++){
   const f=6*q+x;b.attempts++;
   // Test a missing composition, never an unsupported base address.
   if(!counts[f]||pairs.has(e*n+f)||access[e].length>=12){b.rejected++;continue}
   const d=g.dest.slice(),o=g.emit.slice();d[e]=z;
   d.push(...d.slice(q*6,q*6+6));o.push(...o.slice(q*6,q*6+6));o[6*z+x]^=1;
   const alt={size:z+1,dest:d,emit:o},prefix=access[e]+x;
   const phi=[1,Math.log1p(counts[e]),Math.log1p(counts[f]),Math.log1p(arrive[q]),
    +(q===0),+(Math.floor(e/6)===q),+(g.dest[f]===q),+(g.emit[e]===g.emit[f]),
    +(e%6===x),+(g.dest[f]===0),+(Math.floor(e/6)===0),prefix.length/12,
    counts[e]/(1+arrive[q]),counts[f]/arrive[q],+(g.emit[f]===1)];
   options.push({alt,e,f,prefix,phi});b.generated++;
  }
 }
 return options;
}
function meter(){return {scans:0,attempts:0,rejected:0,generated:0,forecasts:0,declined:0}}
function request(g,rows,avoid,weights,b){
 const opts=propose(g,rows,b);
 const all=opts.sort((a,c)=>score(c.phi,weights)-score(a.phi,weights));
 for(let {e,f,alt,prefix,phi} of all){
  const n=12-prefix.length;
  for(let i=0;i<Math.min(6**n,avoid.size+1);i++){
   const w=prefix+(n?i.toString(6).padStart(n,'0'):'');
   if(avoid.has(w))continue;
   const predictions=[run(g,w),run(alt,w)];b.forecasts+=24;
   if(predictions[0][prefix.length-1]===predictions[1][prefix.length-1])throw Error('no split');
   return {offer:{w,predictions,e,f,at:prefix.length-1,phi},alt};
  }
 }
 b.declined++;
 return null;
}
class Reopen{
 constructor(weights,initial,avoid,priority){
  this.m=new Editor(weights);this.m.add(initial);
  this.cost=meter();this.avoid=new Set(avoid.concat(initial.map(r=>r[0])));
  this.priority=priority;this.saved=null;this.log=[];this.pending=null;
 }
 propose(fuel){
  if(this.pending)throw Error('outstanding');
  const status=this.m.advance(fuel,16),gs=this.m.view().map(v=>v.g);
  const g=this.saved||gs[0];
  if(!g)return {status,action:'unresolved'};
  const candidate=request(g,this.m.rows,this.avoid,this.priority,this.cost);
  if(!candidate)return {status,action:'no covered split'};
  this.pending={...candidate,g};
  return {status,action:'buy',commit:JSON.stringify(candidate.offer)};
 }
 observe(y){
  if(!this.pending||!/^[01]{12}$/.test(y))throw Error('response');
  const {offer,g,alt}=this.pending;
  this.avoid.add(offer.w);
  const choice=offer.predictions.indexOf(y);
  this.saved=[g,alt][choice]||null;
  this.m.add([[offer.w,y]]);
  this.log.push({...offer,y,choice});
  this.pending=null;
  return choice;
 }
 export(fuel){
  if(this.pending)throw Error('unpaid');
  const status=this.m.advance(fuel,16);
  const g=this.saved||this.m.view()[0]?.g;
  if(g&&this.m.rows.some(([w,y])=>run(g,w)!==y))throw Error('inconsistent');
  return {status,raw:g?compile(g):null,g};
 }
}
module.exports={propose,meter,request,Reopen};
