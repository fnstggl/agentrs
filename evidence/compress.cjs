'use strict';
// Infer a posterior on transducers with lazy expansion of missing edges.
// A prefix with no observed suffixes costs nothing to integrate out.
const U=require('./transit.cjs'),P=require('./prior.cjs');
function compact(data,limit=5,size=64,seed=98331){
 const q=new Map(),u=P.rng(seed);
 for(const {path,y} of data){
   const k=path.join(''),v=q.get(k)||{path,counts:[0,0,0],total:0};
   v.counts[y]++;v.total++;q.set(k,v);
 }
 const obs=Array.from(q.values()).sort((a,b)=>a.path.length-b.path.length||b.total-a.total||a.path.join('')-b.path.join(''));
 const base=obs.map(v=>Math.max(...v.counts)),unavoidable=obs.reduce((s,v,i)=>s+v.total-base[i],0);
 const a=new Int8Array(13).fill(-1),leaves=[],hist=new Float64Array(data.length+1);
 let best=Infinity,reads=0,dead=0,branches=0,full=0;
 function step(i,j,s,e,free){
   if(e>best+limit){dead+=3**free;return}
   if(i===obs.length){
     best=Math.min(e,best);
     leaves.push({e,m:a.slice(),n:3**free});
     full+=3**free;hist[e]+=3**free;
     return;
   }
   const v=obs[i];
   if(j===v.path.length){step(i+1,0,a[0],e+base[i]-v.counts[s],free);return}
   const k=v.path[j]*3+s+1;
   reads++;
   if(a[k]>=0){step(i,j+1,a[k],e,free);return}
   branches++;
   for(let x=0;x<3;x++){a[k]=x;step(i,j+1,x,e,free-1)}
   a[k]=-1;
 }
 for(let x=0;x<3;x++){a[0]=x;step(0,0,x,unavoidable,12)}
 if(full+dead!==3**13)throw Error('mass');
 const scale=e=>18**(best-e),total=hist.reduce((s,v,e)=>s+v*scale(e),0);
 const bound=dead*18**(-limit-1)/total,models=[];
 let j=0,before=0;
 const offset=u();
 for(let i=0;i<size;i++){
   const target=total*(i+offset)/size;
   while(j+1<leaves.length){
     const v=leaves[j],z=v.n*scale(v.e);
     if(target<before+z)break;
     before+=z;j++;
   }
   models.push(Array.from(leaves[j].m,x=>x<0?Math.floor(3*u()):x));
 }
 return {models,best,count:hist[best],branches,reads,full,leaves:leaves.length,
         bound,evidence:Math.log(total/3**13)-best*Math.log(18)};
}
module.exports={compact};
if(require.main===module){
 const H=require('./transit_read.cjs').read();
 for(const h of H){
   const t=performance.now(),r=compact(U.read(h.past.map(a=>a.tree))),dt=performance.now()-t;
   const s=h.searches.all,gap=s.evidence-r.evidence;
   if(r.best!==s.low||r.count!==s.best||gap< -1e-10||gap>Math.log1p(r.bound)+1e-10)throw Error('posterior');
   delete r.models;
   console.log(JSON.stringify({id:h.id,...r,dt,gap}));
 }
}
