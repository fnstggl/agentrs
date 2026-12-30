'use strict';
const {rng,Editor,blank,run}=require('./editor');
function alphabet(seed,letters){
 const a=[...letters],r=rng(seed);
 for(let j=a.length-1;j>0;j--){
  let k=Math.floor((j+1)*r());[a[j],a[k]]=[a[k],a[j]];
 }
 return a;
}
function words(seed,n,width){
 const r=rng(seed),out=new Set();
 while(out.size<n)out.add(Array.from({length:width},()=>Math.floor(6*r())).join(''));
 return [...out];
}
function label(a,accept){
 return w=>{
  let s='',y='';
  for(let c of w){s+=a[+c];y+=+accept(s)}
  return y;
 };
}
function training(i){
 const seed=77121+i*97331;
 const a=alphabet(seed,['01.-+e','23. 0e','123+-.','1eE034'][i%4]);
 const f=label(a,s=>!Number.isNaN(Number(s)));
 return words(seed+812,32,12).map(w=>[w,f(w)]);
}
function test(i){
 const seed=981431+i*16901;
 const a=alphabet(seed,'01.-+e');
 const f=label(a,s=>{try{return typeof JSON.parse(s)==='number'}catch{return false}});
 return {answer:f,words:words(seed+777,32,12),queries:words(seed+319,128,24)};
}
function optimize(){
 const r=rng(39201),tapes=Array.from({length:24},(_,i)=>training(i));
 const candidates=[blank(),...Array.from({length:15},()=>blank().map(()=>2*r()-1))];
 const trials=candidates.map((w,j)=>{
  const records=tapes.map(rows=>{
   const m=new Editor(w);m.add(rows.slice(0,8));m.advance(1200,1);
   const g=m.view()[0]?.g;
   let hits=0;
   if(g)for(let [x,y] of rows.slice(8)){
    const s=run(g,x);
    for(let k=0;k<12;k++)hits+=+(s[k]===y[k]);
   }
   return [hits,m.work.nodes,m.work.reject,m.work.steps,g?.size||0];
  });
  const value=records.reduce((s,[hits,n])=>s+hits-12*n/1200,0);
  return {j,w,value,records};
 });
 const best=trials.slice().sort((a,b)=>b.value-a.value)[0];
 return {winner:best.j,w:best.w,trials};
}
module.exports={training,test,optimize};
if(require.main===module)console.log(JSON.stringify(optimize()));
