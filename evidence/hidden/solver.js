'use strict';
const {bind}=require('../factors/search');
function meter(){return {encoded:0,visits:0,steps:0,tried:0,conflict:0,refuted:0,capped:0,skipped:0,fit:0}}
function encode(mod,rows,b){
 const r=[];
 for(let [w,y] of rows){
  if(!/^[0-5]+$/.test(w)||!/^[01]+$/.test(y)||y.length!==w.length)throw Error('invalid tape');
  let q=0;
  for(let j=0;j<w.length;j++){
   const addr=q*6+(+w[j]);
   r.push(addr,+y[j],j+1===w.length?-1:(+w[j+1])*2+(+y[j+1]));
   q=mod.table[addr];b.encoded++;
  }
 }
 return Int16Array.from(r);
}
// A binding fixes the first coordinate of every visited prefix. Infer
// the smallest feasible multiplicity by searching the second coordinate.
// An edge stores a joint prediction (next local class, current bit).
function solve(mod,r,k,cap,b){
 const n=6*mod.d*k,edge=new Int16Array(n).fill(-1);
 const used=new Uint8Array(mod.d);used[0]=1;
 const counts=new Uint16Array(n),label=new Uint8Array(n),suffix=new Uint16Array(n);
 let left=cap;
 function dfs(){
  if(left===0)return 'cap';
  left--;b.visits++;counts.fill(0);suffix.fill(0);
  let hit=0,best=-1,local=0;
  for(let j=0;j<r.length;j+=3){
   const a=r[j]*k+local,y=r[j+1],next=r[j+2],v=edge[a];
   b.steps++;
   if(v>=0){
    if((v&1)!==y){b.conflict++;return false}
    local=next<0?0:v>>1;
    continue;
   }
   if(counts[a]&&label[a]!==y){b.conflict++;return false}
   label[a]=y;
   if(next>=0){
    // Same current edge forces a common successor. It must also
    // agree on the next bit if the following commands coincide.
    if(suffix[a]&(1<<(next^1))){b.conflict++;return false}
    suffix[a]|=1<<next;
   }
   if(++counts[a]>hit){best=a;hit=counts[a]}
   while(r[j+2]>=0)j+=3;
   local=0;
  }
  if(best<0)return true;
  const q=mod.table[Math.floor(best/k)],before=used[q],bit=label[best];
  // Unseen class names are interchangeable within a destination.
  for(let z=0;z<=before&&z<k;z++){
   edge[best]=2*z+bit;used[q]=Math.max(before,z+1);b.tried++;
   const result=dfs();
   if(result)return result;
  }
  used[q]=before;edge[best]=-1;return false;
 }
 const outcome=dfs();
 if(outcome==='cap'){b.capped++;return null}
 if(!outcome){b.refuted++;return false}
 b.fit++;return {mod,k,edge:[...edge]};
}
class Pool{
 constructor(bank,cap=2048,max=3){
  this.lib=bind(bank);this.cap=cap;this.max=max;
  this.dead=new Set();this.rows=[];this.bill=meter();
 }
 add(rows){
  this.rows.push(...rows);
  const b=this.bill,data=[],levels=[];
  for(let k=1;k<=this.max;k++){
   const fits=[],start={...b};
   for(let [i,m] of this.lib.entries()){
    let id=k+':'+i;
    if(this.dead.has(id)){b.skipped++;continue}
    data[i]??=encode(m,this.rows,b);
    const a=solve(m,data[i],k,this.cap,b);
    if(a===false)this.dead.add(id);
    if(a)fits.push(a);
   }
   levels.push({k,...Object.fromEntries(Object.keys(b).map(key=>[key,b[key]-start[key]]))});
   if(fits.length)return {fits,levels};
  }
  return {fits:[],levels};
 }
}
function fill(m,alt=0){
 const {edge,k}=m;
 return edge.map((v,i)=>{
  if(v>=0)return v;
  const off=i-i%k;let diff=0;
  for(let j=off;j<off+k;j++)if(edge[j]>=0)diff+=(edge[j]&1)?1:-1;
  return 2*(alt%k)+((+(diff>0))^(alt&1));
 });
}
function machine(m,alt=0){
 const {mod,k}=m,edge=fill(m,alt),dest=[],emit=[];
 for(let q=0;q<mod.d;q++)for(let z=0;z<k;z++)for(let x=0;x<6;x++){
  const a=6*q+x,v=edge[k*a+z];
  dest.push(mod.table[a]*k+(v>>1));emit.push(v&1);
 }
 return {size:mod.d*k,dest,emit};
}
function compile(m,arm='live'){
 const {mod,k}=m,edge=fill(m),nodes=[['input'],['constant',0]],initial=[0];
 const add=(...op)=>nodes.push(op)-1;
 const c=add('combine',add('affine',add('read',0),6,0),0);
 add('write',0,add('gather',c,mod.table));
 let key=c;
 if(k>1){
  initial.push(0);
  let z=add('read',1);
  if(arm==='cut')z=1;
  if(arm==='sham')z=add('combine',z,1);
  key=add('combine',add('affine',c,k,0),z);
  add('write',1,add('gather',key,edge.map(v=>v>>1)));
 }
 const out=add('gather',key,edge.map(v=>v&1));
 return JSON.stringify({nodes,initial,out});
}
module.exports={Pool,meter,solve,encode,machine,compile};
