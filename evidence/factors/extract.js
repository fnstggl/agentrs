'use strict';
const {Frontier}=require('../latent_lab/frontier');
// Enumerate equivalence relations respected by all observed actions.
function* partitions(size,a=[0],high=0){
 if(a.length===size){if(high>0&&high+1<size)yield a;return}
 for(let x=0;x<=high+1;x++)yield* partitions(size,[...a,x],Math.max(high,x));
}
function* orders(a){
 if(!a.length){yield [];return}
 for(let x of a)for(let tail of orders(a.filter(t=>t!==x)))yield [x,...tail];
}
function canonical(ops){
 const n=ops[0].length,all=[];
 for(let p of orders(Array.from({length:n-1},(_,i)=>i+1))){
  const names=[0,...p];
  all.push(ops.map(op=>names.map(t=>names.indexOf(op[t])).join('')).sort().join('/'));
 }
 return all.sort()[0];
}
function factors(g){
 const results=new Map();
 for(let a of partitions(g.size)){
  const n=Math.max(...a)+1;
  const ops=Array.from({length:6},()=>Array(n).fill(-1));
  let ok=true;
  for(let i=0;i<g.size;i++)for(let j=0;j<6;j++){
   const next=a[g.dest[i*6+j]],cur=ops[j][a[i]];
   if(cur!==-1&&cur!==next)ok=false;
   ops[j][a[i]]=next;
  }
  if(ok)results.set(canonical(ops),a);
 }
 return [...results.entries()];
}
function discover(rows,limit=200000){
 const f=new Frontier(6,6);
 f.add(rows);
 const status=f.advance(limit,2);
 const bill=f.work;
 if(status!=='complete'||f.live.length!==1||f.live[0].edges.includes(-1))
  return {status,bill,learned:[]};
 const g=f.programs(1)[0];
 return {status,bill,g,learned:factors(g)};
}
function share(results){
 const present=results.map(x=>new Set(x.learned.map(([s])=>s)));
 if(!present.length)return [];
 return [...present[0]].filter(s=>present.every(p=>p.has(s))).sort();
}
module.exports={canonical,discover,factors,share,orders};
