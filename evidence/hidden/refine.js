'use strict';
const {bind}=require('../factors/search');
// Prefix identities are observable. A common continuation with a different
// response is a certificate that the two prefixes cannot share a state.
function tape(rows){
 const arcs=[Array(6).fill(-1)],parents=[-1],cmd=[-1],ys=[-1];
 for(const [w,y] of rows){
  if(!/^[0-5]+$/.test(w)||!/^[01]+$/.test(y)||y.length!==w.length)throw Error('rows');
  let a=0;
  for(let i=0;i<w.length;i++){
   let x=+w[i],d=arcs[a][x];
   if(d<0){
    arcs[a][x]=d=arcs.length;arcs.push(Array(6).fill(-1));
    parents.push(a);cmd.push(x);ys.push(+y[i]);
   }
   if(ys[d]!==+y[i])throw Error('non deterministic');
   a=d;
  }
 }
 const n=arcs.length,conf=new Uint8Array(n*n),degree=new Int32Array(n);
 for(let a=n-1;a>=0;a--)for(let b=n-1;b>a;b--){
  for(let x=0;x<6;x++){
   const u=arcs[a][x],v=arcs[b][x];
   if(u<0||v<0)continue;
   if(ys[u]!==ys[v]||conf[u*n+v]){
    degree[a]++;degree[b]++;conf[a*n+b]=conf[b*n+a]=1;break;
   }
  }
 }
 const order=Array.from({length:n},(_,i)=>i).sort((i,j)=>degree[j]-degree[i]);
 return {n,conf,order,parents,cmd,ys};
}
function meter(){return {visits:0,rounds:0,arcs:0,refuted:0,capped:0,fit:0,conflict:0,skipped:0,clique:0}}
function locate(m,t){
 const {n,parents:p,cmd:x,conf,order}=t;
 const q=new Int32Array(n),address=new Int32Array(n);
 for(let i=1;i<n;i++){address[i]=6*q[p[i]]+x[i];q[i]=m.table[address[i]]}
 const anchors=Array.from({length:m.d},()=>[]);anchors[0].push(0);
 for(const a of order){
  if(a&&anchors[q[a]].every(b=>conf[a*n+b]))anchors[q[a]].push(a);
 }
 return {address,anchors,q};
}
function search(mod,t,pre,k,cap,b){
 const {n,parents:p,ys:y,conf,order}=t,{address,anchors,q}=pre;
 const all=(1<<k)-1,dim=k*6*mod.d;
 const init=new Uint8Array(n).fill(all);
 for(let group of anchors){
  if(group.length>k){b.clique++;b.refuted++;return false}
  for(let i=0;i<group.length;i++){
   const a=group[i];
   init[a]=1<<i;
   for(let h=0;h<n;h++)if(q[h]===q[a]&&conf[a*n+h])init[h]&=~(1<<i);
  }
 }
 const labels=new Int8Array(dim),dests=new Uint8Array(dim),weight=new Int32Array(n);
 const index=v=>31-Math.clz32(v);
 let fuel=cap;
 function branch(mask){
  if(!fuel)return null;
  fuel--;b.visits++;
  let change=true;
  while(change){
   change=false;b.rounds++;
   labels.fill(-1);dests.fill(all);
   // Determinism forces equality of all successors of a resolved address.
   for(let i=1;i<n;i++){
    b.arcs++;
    const a=mask[p[i]];
    if(!a||!mask[i])return false;
    if(a&(a-1))continue;
    const j=k*address[i]+index(a);
    if(labels[j]>=0&&labels[j]!==y[i])return false;
    labels[j]=y[i];dests[j]&=mask[i];
    if(!dests[j])return false;
   }
   // Revise both ends of a transition. An unbound label is never
   // treated as negative evidence. Further conflicts may emerge later.
   weight.fill(0);
   for(let i=1;i<n;i++){
    b.arcs++;
    let left=0,right=0;
    for(let z=mask[p[i]];z;z&=z-1){
     const v=z&-z,j=k*address[i]+index(v);
     if(labels[j]<0||labels[j]===y[i]&&(dests[j]&mask[i])){
      left|=v;right|=dests[j];
     }
    }
    if(!left||!(right&mask[i]))return false;
    if(left!==mask[p[i]]){mask[p[i]]=left;change=true}
    if((right&mask[i])!==mask[i]){mask[i]&=right;change=true}
    if(left&(left-1))weight[p[i]]+=1;
    else if(mask[i]&(mask[i]-1))weight[i]+=8;
   }
  }
  let pivot=-1,high=0;
  for(let i of order)if(weight[i]>high){pivot=i;high=weight[i]}
  if(pivot===-1){
   const edge=Array.from(labels,(v,i)=>v<0?-1:2*index(dests[i])+v);
   return {mod,k,edge};
  }
  for(let a=mask[pivot];a;a&=a-1){
   const next=mask.slice();next[pivot]=a&-a;
   const f=branch(next);
   if(f!==false)return f;
   b.conflict++;
  }
  return false;
 }
 const sol=branch(init);
 if(sol)b.fit++;else if(sol===false)b.refuted++;else b.capped++;
 return sol;
}
class Refine{
 constructor(bank,cap=128,max=3){
  this.lib=bind(bank);this.dead=new Set();this.rows=[];this.cap=cap;this.max=max;this.bill=meter();
 }
 add(rows){
  this.rows.push(...rows);
  const t=tape(this.rows),pre=[],levels=[],b=this.bill;
  for(let k=1;k<=this.max;k++){
   const fits=[],start={...b};
   for(let [i,m] of this.lib.entries()){
    let id=k+':'+i;
    if(this.dead.has(id)){b.skipped++;continue}
    pre[i]??=locate(m,t);
    const a=search(m,t,pre[i],k,this.cap,b);
    if(a===false)this.dead.add(id);
    if(a)fits.push(a);
   }
   levels.push({k,...Object.fromEntries(Object.keys(b).map(key=>[key,b[key]-start[key]]))});
   if(fits.length)return {fits,levels};
  }
  return {fits:[],levels};
 }
}
module.exports={Refine,tape,locate,search,meter};
