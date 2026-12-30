'use strict';
const {Editor,blank,rng,run,score}=require('./editor');
function teacher(r){
 const size=2+Math.floor(r()*4),mode=Array.from({length:size},()=>+(r()<.5));
 const dest=[],emit=[],a=r(),b=r();
 for(let i=0;i<size;i++)for(let x=0;x<6;x++){
  const d=r()<a*.8?i:r()<.25?0:Math.floor(r()*size);
  dest.push(d);emit.push(r()<b?mode[d]:+(r()<.5));
 }
 return {size,dest,emit};
}
function collect(seed){
 const r=rng(seed),g=teacher(r);
 const rows=Array.from({length:32},()=>{
  const w=Array.from({length:12},()=>Math.floor(6*r())).join('');
  return [w,run(g,w)];
 });
 const candidates=new Map(),work={};
 // No state names, syntax or machine parameters cross the practice port.
 for(let j=0;j<4;j++){
  const m=new Editor(blank(),j===0?0:1,seed+179*j);
  m.add(rows.slice(0,8));m.advance(1800,12);
  for(let [k,v] of Object.entries(m.work))work[k]=(work[k]||0)+v;
  for(const c of m.view()){
   if(rows.slice(0,8).some(([w,y])=>run(c.g,w)!==y))throw Error('fit');
   candidates.set(JSON.stringify(c.g),c);
  }
 }
 const models=[];
 for(let {g,phi} of candidates.values()){
  let hits=0;
  for(let [w,y] of rows.slice(8)){
   const pred=run(g,w);
   for(let i=0;i<12;i++)hits+=+(y[i]===pred[i]);
  }
  models.push({phi,hits});
 }
 return {seed,work,models};
}
function fit(training){
 const w=blank(),accum=w.map(()=>1);
 for(let epoch=0;epoch<12;epoch++)for(let {models} of training){
  if(models.length<2)continue;
  const softmax=values=>{
   const peak=Math.max(...values),ex=values.map(v=>Math.exp(v-peak)),sum=ex.reduce((a,b)=>a+b);
   return ex.map(v=>v/sum);
  };
  const target=softmax(models.map(m=>m.hits/12)),p=softmax(models.map(m=>score(m.phi,w)));
  for(let i=0;i<w.length;i++){
   let grad=.01*w[i];
   for(let j=0;j<models.length;j++)grad+=models[j].phi[i]*(p[j]-target[j]);
   accum[i]+=grad*grad;w[i]-=.15*grad/Math.sqrt(accum[i]);
  }
 }
 return w;
}
function evaluate(data,w){
 let raw=0,learned=0,oracle=0,n=0;
 const pairs=[];
 for(let {models} of data){
  if(!models.length){pairs.push(null);continue}
  n++;
  const hits=models.slice().sort((a,b)=>score(b.phi,w)-score(a.phi,w))[0].hits;
  const best=Math.max(...models.map(m=>m.hits));
  raw+=models[0].hits;learned+=hits;oracle+=best;
  pairs.push([models[0].hits,hits,best]);
 }
 return {n,raw,learned,oracle,denom:data.length*288,pairs};
}
function train(){
 const data=Array.from({length:256},(_,i)=>collect(11831+i*7919));
 const w=fit(data.slice(0,192));
 const work={};
 for(let t of data)for(let [k,v] of Object.entries(t.work))work[k]=(work[k]||0)+v;
 return {w,training:evaluate(data.slice(0,192),w),validation:evaluate(data.slice(192),w),
 work,proposals:data.map(d=>d.models.length)};
}
module.exports={train,collect,teacher};
if(require.main===module)console.log(JSON.stringify(train()));
