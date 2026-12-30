'use strict';
// A constrained question for a learned program. Keep the inherited
// component and every output fixed. Can rewiring the delayed register
// alone fit every paid stream AND predict a different answer along
// a path supported by both contenders' training runs?
function locate(m,s,x){
 const {alphabet:n,k}=m;
 return (n*Math.floor(s/k)+x)*k+s%k;
}
function advance(m,a,z){return m.table[Math.floor(a/m.k)]*m.k+z}
function walk(m,dest,w){
 let s=0,out='';
 for(let c of w){
  const a=locate(m,s,+c);
  if(dest[a]<0)throw Error('unsupported');
  out+=m.emit[a];s=advance(m,a,dest[a]);
 }
 return out;
}
function separate(m,left,right,limit,b){
 const todo=[[0,0,'']],seen=new Set(['0:0']);
 for(let head=0;head<todo.length;head++){
  const [a,c,w]=todo[head];
  if(w.length===limit)continue;
  for(let x=0;x<m.alphabet;x++){
   const i=locate(m,a,x),j=locate(m,c,x);
   b.pairs++;
   if(left[i]<0||right[j]<0)continue;
   if(m.emit[i]!==m.emit[j])return w+x;
   const r=advance(m,i,left[i]),s=advance(m,j,right[j]);
   const key=r+':'+s;
   if(!seen.has(key)){
    seen.add(key);todo.push([r,s,w+x]);
   }
  }
 }
 return null;
}
class Counter{
 constructor(m,capacity=4096){
  const {alphabet:n,k,table,emit}=m;
  if(![n,k,capacity].every(Number.isSafeInteger)||n<1||n>10||k<1||k>32||capacity<1||
   !table.length||table.length%n||emit.length!==table.length*k||
   table.some(x=>!Number.isSafeInteger(x)||x<0||x>=table.length/n)||
   emit.some(x=>x!==0&&x!==1))throw Error('shape');
  this.m={alphabet:n,k,table:[...table],emit:[...emit]};
  this.capacity=capacity;this.rows=[];this.live=[];
  this.open=[new Int16Array(emit.length).fill(-1)];
  this.bill={visits:0,arcs:0,refuted:0,splits:0,pairs:0,peak:1};
 }
 add(rows){
  const next=rows.map(([w,y])=>{
   if(!/^[0-9]+$/.test(w)||[...w].some(x=>+x>=this.m.alphabet)||
     !/^[01]+$/.test(y)||w.length!==y.length)throw Error('data');
   return [w,y];
  });
  this.rows.push(...next);
  for(let i=this.live.length-1;i>=0;i--)this.open.push(this.live[i]);
  this.live=[];
 }
 inspect(d,allowUnknown){
  const m=this.m,used=new Int16Array(d.length).fill(-1);
  for(let [w,y] of this.rows){
   let s=0;
   for(let j=0;j<w.length;j++){
    const a=locate(m,s,+w[j]);
    this.bill.arcs++;
    if(m.emit[a]!==+y[j])return false;
    if(d[a]<0){
     if(!allowUnknown)throw Error('incomplete incumbent');
     return a;
    }
    used[a]=d[a];s=advance(m,a,d[a]);
   }
  }
  return used;
 }
 extend(fuel){
  if(!Number.isSafeInteger(fuel)||fuel<0)throw Error('fuel');
  const b=this.bill;
  while(this.open.length){
   if(!fuel--)return 'paused';
   b.visits++;
   const d=this.open.pop(),res=this.inspect(d,true);
   if(res===false){b.refuted++;continue}
   if(typeof res!=='number'){this.live.push(res);continue}
   if(this.open.length+this.live.length+this.m.k>this.capacity){
    this.open.push(d);return 'memory';
   }
   b.splits++;
   for(let z=this.m.k-1;z>=0;z--){
    const child=d.slice();child[res]=z;this.open.push(child);
   }
   b.peak=Math.max(b.peak,this.open.length+this.live.length);
  }
  return 'complete';
 }
 challenge(incumbent,limit,fuel){
  const m=this.m;
  if(!Number.isSafeInteger(limit)||limit<1||incumbent.length!==m.emit.length||
    incumbent.some(v=>!Number.isInteger(v)||v<0||v>=m.k))throw Error('query');
  const left=this.inspect(incumbent,false);
  if(left===false)throw Error('incumbent refuted');
  const status=this.extend(fuel);
  let best=null;
  for(let alt of this.live){
   const w=separate(m,left,alt,limit,this.bill);
   if(w&&(!best||w.length<best.w.length||w.length===best.w.length&&w<best.w))
    best={w,left:walk(m,left,w),right:walk(m,alt,w),dest:Array.from(alt,(v,i)=>v<0?incumbent[i]:v)};
  }
  return {status,best};
 }
}
function fromModel(model,alphabet=6){
 const {mod,k,edge}=model;
 if(edge.some(v=>v<0))throw Error('complete model required');
 return {m:{alphabet,k,table:mod.table,emit:edge.map(v=>v&1)},dest:edge.map(v=>v>>1)};
}
module.exports={Counter,walk,fromModel};
