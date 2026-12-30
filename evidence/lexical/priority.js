'use strict';
const {Editor,blank,rng,score,run}=require('./editor');
const {propose,meter}=require('./fork');
const {training}=require('./numeric');
// Learn which missing composition most often refutes a state merge.
// Use the same practice source as numeric.js. One training history is
// charged eight initial streams plus every distinct prefix tested.
function practice(i){
 const seed=77121+i*97331,r=rng(seed),a=[...['01.-+e','23. 0e','123+-.','1eE034'][i%4]];
 for(let j=5;j>0;j--){const k=Math.floor((j+1)*r());[a[j],a[k]]=[a[k],a[j]]}
 const initial=training(i).slice(0,8);
 const m=new Editor(blank());m.add(initial);const status=m.advance(1200,1);
 const g=m.view()[0]?.g,b=meter();
 const records=[],cache=new Map();
 if(g)for(let {prefix,phi,e,f,alt} of propose(g,initial,b)){
  const left=run(g,prefix).at(-1),right=run(alt,prefix).at(-1);
  if(left===right)throw Error('identical');
  if(!cache.has(prefix)){
   const result=+(!Number.isNaN(Number([...prefix].map(x=>a[x]).join(''))));
   cache.set(prefix,result);
  }
  records.push({phi,e,f,prefix,target:+(cache.get(prefix)!==+left)});
 }
 return {i,status,work:m.work,b,paid:cache.size,records};
}
function fit(){
 const data=Array.from({length:96},(_,i)=>practice(i));
 const w=blank(),acc=w.map(()=>1);
 for(let e=0;e<20;e++)for(let {records} of data.slice(0,64)){
  for(let {phi,target} of records){
   const p=1/(1+Math.exp(-score(phi,w)));
   for(let i=0;i<w.length;i++){
    const grad=(target-p)*phi[i]-.001*w[i];
    acc[i]+=grad*grad;w[i]+=.2*grad/Math.sqrt(acc[i]);
   }
  }
 }
 const bills=data.map(({status,work,b,paid,records})=>{
  const first=records[0]?.target??null;
  const learned=records.slice().sort((a,c)=>score(c.phi,w)-score(a.phi,w))[0]?.target??null;
  const simple=records.slice().sort((a,c)=>a.prefix.length-c.prefix.length)[0]?.target??null;
  return [status,work.nodes,work.steps,work.reject,b.attempts,b.rejected,paid,first,learned,simple,
   records.filter(v=>v.target).length];
 });
 return {w,bills};
}
module.exports={fit,practice};
if(require.main===module)console.log(JSON.stringify(fit()));
