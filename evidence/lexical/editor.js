'use strict';
// Input and state names are anonymous. Partial programs are disjoint
// classes of completions, regardless of their current prediction score.
function rng(seed){
 return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
}
function run(g,w){
 let s=0,y='';
 for(let x of w){const e=s*6+(+x);s=g.dest[e];y+=g.emit[e]}
 return y;
}
// Shared statistics of a possible merge. No host or target access.
function features(edge,size,key,y,dst){
 const src=Math.floor(key/6),x=key%6;
 let same=0,other=0,to=0,neg=0,hit=0,miss=0,seen=0,ones=0;
 for(let j=0;j<6*size;j++){
  const v=edge[j];if(v<0)continue;
  if((v>>1)===dst){
   if((v&1)===y)to++;else neg++;
   if(j%6===x)same++;
  }else if(j%6===x)other++;
  if(Math.floor(j/6)===dst){
   seen++;ones+=v&1;
   const w=edge[j%6+src*6];
   if(w>=0){if((w&1)===(v&1))hit++;else miss++}
  }
 }
 const fresh=dst===size;
 return [+fresh,+(src===dst),+(dst===0),+(same>0),+(other>0),Math.log1p(to),Math.log1p(neg),
  +(to>0&&neg===0),hit/6,miss/6,seen/6,(y?ones:seen-ones)/6,+fresh*size/6,
  +(edge[x]>=0&&(edge[x]&1)!==y&&src===dst),+(src===0&&fresh)];
}
const blank=()=>Array(15).fill(0);
function score(a,w){return a.reduce((s,v,i)=>s+v*w[i],0)}
function object(node){
 const {edge,size}=node,dest=[],emit=[];
 for(let i=0;i<6*size;i++){
  const v=edge[i];
  if(v<0){
   let diff=0;
   for(let j=6*Math.floor(i/6);j<6*Math.floor(i/6)+6;j++)
    if(edge[j]>=0)diff+=edge[j]&1?1:-1;
   dest.push(Math.floor(i/6));emit.push(+(diff>0));
  }else{dest.push(v>>1);emit.push(v&1)}
 }
 return {size,dest,emit};
}
class Editor{
 constructor(weights,noise=0,seed=1,max=10){
  this.w=weights;this.noise=noise;this.random=rng(seed);this.max=max;
  this.open=[];this.solved=[];this.k=0;this.rows=[];this.exhausted=[];
  this.work={nodes:0,steps:0,reject:0,branches:0,reused:0,peak:0,accepted:0};
 }
 add(rows){
  for(const [w,y] of rows)if(!/^[0-5]+$/.test(w)||!/^[01]+$/.test(y)||w.length!==y.length)throw Error('rows');
  this.rows.push(...rows);
  if(rows.length){
   this.work.reused+=this.solved.length;
   this.open.push(...this.solved.reverse());this.solved=[];
  }
 }
 inspect(node){
  const {edge}=node;
  let best=-1,count=0;
  const hits=new Int16Array(edge.length),b=this.work;
  for(let j=node.start;j<this.rows.length;j++){
   const [w,y]=this.rows[j];
   let s=0;
   for(let i=0;i<w.length;i++){
    b.steps++;
    const key=s*6+(+w[i]),v=edge[key],bit=+y[i];
    if(v<0){
     if(hits[key]&&(hits[key]&1)!==bit)return false;
     hits[key]=(hits[key]+2)|bit;
     if((hits[key]>>1)>count){best=key;count=hits[key]>>1}
     break;
    }
    if((v&1)!==bit)return false;
    s=v>>1;
   }
  }
  return best<0?true:[best,hits[best]&1];
 }
 advance(limit,cap=32){
  const b=this.work,until=b.nodes+limit;
  while(true){
   if(this.solved.length>=cap)return 'sample';
   if(!this.open.length){
    if(this.solved.length)return 'complete';
    if(this.k)this.exhausted.push(this.k);
    if(this.k===this.max)return 'impossible';
    this.k++;
    this.open.push({edge:new Int16Array(6*this.k).fill(-1),size:1,start:0,phi:blank()});
   }
   if(b.nodes>=until)return 'paused';
   const node=this.open.pop();b.nodes++;
   const r=this.inspect(node);
   if(!r){b.reject++;continue}
   if(r===true){node.start=this.rows.length;this.solved.push(node);b.accepted++;continue}
   const [key,y]=r,group=[];
   for(let d=0;d<=node.size&&d<this.k;d++){
    const f=features(node.edge,node.size,key,y,d);
    const edge=node.edge.slice();edge[key]=2*d+y;
    const phi=node.phi.map((v,i)=>v+f[i]);
    group.push({edge,trace:this.trace?{f,parent:node.trace}:null,size:Math.max(node.size,d+1),start:node.start,phi,
     priority:score(f,this.w)+this.noise*(this.random()-.5)});
    b.branches++;
   }
   group.sort((a,b)=>b.priority-a.priority);
   if(this.trace){
    for(let i=0;i<group.length;i++)group[i].trace.refuted=group.slice(0,i).map(g=>g.trace.f);
   }
   this.open.push(...group.reverse());b.peak=Math.max(b.peak,this.open.length);
  }
 }
 view(){
  return this.solved.map(o=>({g:object(o),phi:o.phi,value:score(o.phi,this.w)})).sort((a,b)=>b.value-a.value);
 }
}
function compile(g,arm='live'){
 const nodes=[['input'],['constant',0]],initial=[];
 const add=(...v)=>nodes.push(v)-1;
 let s=1;
 if(g.size>1){
  initial.push(0);s=add('read',0);
  if(arm==='cut')s=1;
  if(arm==='sham')s=add('combine',s,1);
 }
 const key=add('combine',add('affine',s,6,0),0);
 if(g.size>1)add('write',0,add('gather',key,g.dest));
 const out=add('gather',key,g.emit);
 return JSON.stringify({initial,nodes,out});
}
module.exports={rng,run,blank,Editor,compile,score};
