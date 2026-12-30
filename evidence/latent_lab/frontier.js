'use strict';
// Persistent partial programs, including every unexamined sibling. A node
// denotes all completions of the assigned transitions modulo state renaming.
class Frontier{
 constructor(n,max,cap=4096){
  if(![n,max,cap].every(Number.isInteger)||n<1||n>9||max<1||max>32||cap<1)throw Error('limits');
  this.n=n;this.max=max;this.cap=cap;this.rows=[];this.k=1;
  this.stack=[this.root()];this.live=[];this.exhausted=[];this.pending=[];
  this.work={steps:0,visits:0,reject:0,children:0,checked:0,peak:1};
 }
 root(){
  return {size:1,edges:new Int16Array(this.n*this.k).fill(-1),start:0};
 }
 add(rows){
  for(let [w,y] of rows){
   if(typeof w!=='string'||typeof y!=='string'||!w.length||w.length!==y.length||
     w.length>4096||[...w].some(x=>x<'0'||x>=String(this.n))||!/^[01]+$/.test(y))throw Error('measurement');
  }
  if(rows.length){
   // Existing leaves may now split. Old observations follow assigned
   // edges through them, so these leaves only need the new constraints.
   this.rows.push(...rows.map(([w,y])=>[w,y]));
   this.pending.push(...this.live.slice().reverse());this.live=[];
  }
 }
 inspect(node){
  const count=new Map(),W=this.work;
  let best=-1,many=0;
  W.visits++;
  for(let j=node.start;j<this.rows.length;j++){
   let [w,y]=this.rows[j],s=0;
   W.checked++;
   for(let t=0;t<w.length;t++){
    W.steps++;
    const i=s*this.n+Number(w[t]),edge=node.edges[i],b=Number(y[t]);
    if(edge<0){
     const entry=count.get(i)||{b,hits:0};
     if(entry.b!==b)return false;
     entry.hits++;count.set(i,entry);
     if(entry.hits>many){best=i;many=entry.hits}
     break;
    }
    if((edge&1)!==b)return false;
    s=edge>>1;
   }
  }
  return best<0?true:{i:best,b:count.get(best).b};
 }
 advance(limit,target){
  if(!Number.isSafeInteger(limit)||limit<0||!Number.isSafeInteger(target)||target<1)throw Error('budget');
  const end=this.work.visits+limit;
  while(this.k<=this.max){
   if(this.live.length>=target)return 'sample';
   if(!this.pending.length&&!this.stack.length){
    if(this.live.length)return 'complete';
    this.exhausted.push(this.k++);
    if(this.k>this.max)break;
    this.stack.push(this.root());
   }
   if(this.work.visits>=end)return 'paused';
   const list=this.pending.length?this.pending:this.stack;
   const node=list.pop(),result=this.inspect(node);
   if(result===false){this.work.reject++;continue}
   if(result===true){
    node.start=this.rows.length;this.live.push(node);
   }else{
    const width=Math.min(this.k,node.size+1);
    if(this.pending.length+this.live.length+this.stack.length+width>this.cap){
     list.push(node);return 'memory';
    }
    for(let d=width-1;d>=0;d--){
     const edges=node.edges.slice();
     edges[result.i]=2*d+result.b;
     this.stack.push({size:Math.max(node.size,d+1),edges,start:node.start});
     this.work.children++;
    }
   }
   this.work.peak=Math.max(this.work.peak,this.live.length+this.pending.length+this.stack.length);
  }
  return 'impossible';
 }
 programs(target){
  const out=[];
  // Symmetric guesses for unsupported edges. These are forecasts,
  // never used for pruning the partial programs.
  for(let second of [false,true])for(let node of this.live){
   if(out.length>=target)return out;
   const edges=node.edges.slice(0,this.n*node.size);
   if(second&&!edges.includes(-1))continue;
   out.push({size:node.size,dest:Array.from(edges,x=>x<0?(second?node.size-1:0):x>>1),
    emit:Array.from(edges,x=>x<0?Number(second):x&1)});
  }
  return out;
 }
}
module.exports={Frontier};
