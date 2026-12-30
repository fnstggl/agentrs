'use strict';
// For two opposite readings at least one retained state must differ.
// Each bit of a column names a possible recurrent feature. Intersecting
// columns finds the last feature without fitting every truth table.
const {orders}=require('./extract');
const N=6;
function bind(bank){
 const all=new Map();
 for(const code of bank){
  const ops=code.split('/'),d=ops[0].length;
  if(ops.length!==6||d<2||d>5||ops.some(op=>op.length!==d||[...op].some(v=>!(+v>=0&&+v<d))))throw Error('invalid fragment');
  for(let p of orders([0,1,2,3,4,5])){
   const table=[];
   for(let i=0;i<d;i++)for(let x of p)table.push(+ops[x][i]);
   all.set(table.join(''),{d,table});
  }
 }
 return [...all.values()];
}
function stats(){
 return {cells:0,pairs:0,compared:0,words:0,branches:0,rejected:0,read:0,pruned:0,projected:0};
}
function encode(lib,rows,work){
 const labels=[],trace=[];
 for(const [w,y] of rows){
  if(!/^[0-5]{12}$/.test(w)||!/^[01]{12}$/.test(y))throw Error('receipt');
  const s=new Uint8Array(lib.length);
  for(let t=0;t<w.length;t++){
   const x=Number(w[t]),a=new Uint8Array(lib.length);
   labels.push(Number(y[t]));
   for(let i=0;i<lib.length;i++)a[i]=s[i]=lib[i].table[s[i]*N+x];
   work.cells+=lib.length;trace.push(a);
  }
 }
 return {trace,labels};
}
function constraints(data,work){
 const {trace:a,labels:y}=data,n=y.length,m=a[0].length,B=Math.ceil(m/32);
 // Limit peak allocation. Several distinct learned symmetries can be
 // consistent with the donors. Never select the one favored by the host.
 if(m>1440||n>384||!m)throw Error('size');
 const cuts=new Uint32Array(Math.floor(n*n/4)*B);
 const left=new Uint16Array(Math.floor(n*n/4)),right=new Uint16Array(left.length);
 let p=0;
 for(let i=1;i<n;i++)for(let j=0;j<i;j++)if(y[i]!==y[j]){
  left[p]=i;right[p]=j;
  const off=p*B;
  for(let k=0;k<m;k++)if(a[i][k]===a[j][k])cuts[off+(k>>5)]|=1<<(k&31);
  p++;
 }
 work.pairs+=p; work.compared+=p*m;
 return {B,p,left,right,cuts};
}
function enumerate(lib,data,work,start=1,stop=3,max=4096){
 const m=lib.length;
 if(!m)return {size:0,choices:[],full:true};
 const {B,p,cuts}=constraints(data,work);
 const out=[],rows=new Int32Array(p),alive=new Int32Array(B);
 for(let size=start;size<=stop;size++){
  for(let i=0;i<=m-size;i++){
   const a=i>>5,mask=1<<(i&31);
   let n=0;
   for(let k=0;k<p;k++)if(cuts[k*B+a]&mask)rows[n++]=k*B;
   work.compared+=p;
   if(size===1){
    if(!n)out.push([i]);else work.rejected++;
    continue;
   }
   for(let j=i+1;j<=m-size+1;j++){
    work.branches++;
    const b=j>>5,u=1<<(j&31);
    if(size===2){
     let ok=true;
     for(let k=0;k<n;k++){
      work.compared++;
      if(cuts[rows[k]+b]&u){ok=false;break}
     }
     if(ok)out.push([i,j]);else work.rejected++;
    }else{
     const first=(j+1)>>5;
     alive.fill(-1,first);
     alive[first]<<=(j+1)&31;
     if(m&31)alive[B-1]&=(1<<(m&31))-1;
     let valid=true;
     for(let k=0;k<n;k++){
      const off=rows[k];work.compared++;
      if(!(cuts[off+b]&u))continue;
      let any=0;
      for(let t=first;t<B;t++)any|=(alive[t]&=~cuts[off+t]);
      work.words+=B-first;
      if(!any){valid=false;break}
     }
     if(!valid){work.rejected++;continue}
     for(let t=first;t<B;t++){
      let bits=alive[t];
      while(bits){
       const k=t*32+31-Math.clz32(bits&-bits);
       out.push([i,j,k]);bits&=bits-1;
      }
     }
    }
    if(out.length>=max)return {size,choices:out.slice(0,max),full:false};
   }
  }
  if(out.length)return {size,choices:out,full:true};
 }
 return {size:0,choices:[],full:true};
}
function shape(lib,index,data,work,allowConflict=false){
 const modules=index.map(i=>lib[i]);
 const entries=modules.reduce((s,m)=>s*m.d,1);
 const hist=Array.from({length:entries},()=>[0,0]);
 const {trace,labels}=data;
 let conflicts=0,global=0;
 for(let t=0;t<labels.length;t++){
  let at=0;
  for(let i of index)at=at*lib[i].d+trace[t][i];
  const b=labels[t];global+=b;
  work.read++;
  if(hist[at][1-b]>hist[at][b])conflicts++;
  if(conflicts&&!allowConflict)return null;
  hist[at][b]++;
 }
 const missing=[],output=hist.map(([a,b],i)=>{
  if(!a&&!b)missing.push(i);
  return a===b?+(global*2>labels.length):+(b>a);
 });
 return {modules,output,missing,conflicts};
}
function bestOne(lib,data,work){
 let best=null;
 for(let i=0;i<lib.length;i++){
  const g=shape(lib,[i],data,work,true);
  if(!best||g.conflicts<best.conflicts)best=g;
 }
 return best;
}
class Search{
 constructor(bank,order=3){
  this.lib=bind(bank);this.rows=[];this.work=stats();this.order=order;
  this.space=null;this.data={trace:[],labels:[]};
 }
 add(rows){
  this.rows.push(...rows);
  const data=encode(this.lib,rows,this.work);
  this.data.trace.push(...data.trace);this.data.labels.push(...data.labels);
  const f=this.space;
  if(f&&f.size){
   const before=f.choices.length;
   f.choices=f.choices.filter(x=>shape(this.lib,x,this.data,this.work));
   this.work.pruned+=before-f.choices.length;
   if(f.choices.length)return;
  }
  if(f?.full&&!f.size)return;
  const start=f?(f.size+Number(f.full)):1;
  this.space=enumerate(this.lib,this.data,this.work,start,this.order);
 }
 models(cap=32){
  return this.space.choices.slice(0,cap).map(x=>shape(this.lib,x,this.data,this.work));
 }
}
module.exports={bind,stats,encode,enumerate,shape,bestOne,Search};
