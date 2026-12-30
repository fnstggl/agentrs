'use strict';
const {service,goals}=require('./host');
const {runner}=require('./vm');
function diagnosis(r,g){
 const data=r.initial.concat(r.arms.live.log.map(([t,y])=>[t.w,y]));
 const known=new Set(), entries=new Set();
 for(const [w] of data)for(let t=0;t<w.length;t++){
  known.add((t?w[t-1]:'^')+w[t]);
  entries.add(w.slice(0,t+1));
 }
 const stats={missing:42-known.size,unseen:0,repeats:0,observed:0,all:0,newWords:0,repeatWords:0};
 const f=service(r.block,r.k);
 const predict=runner(g.raw);
 const counts=[0,0,0,0];
 for(const w of goals(r.block)){
  const truth=f(w),seq=predict(w),head=g.grades['16'].live.head;
  let any=false,miss=false;
  for(let i=0;i<w.length;i++){
   const v=head[+seq[i]];
   counts[2*(+seq[i])+(+truth[i])]++;
   if(v===+truth[i])continue;
   stats.all++;
   const key=(i?w[i-1]:'^')+w[i];
   if(known.has(key))stats.observed++;else{stats.unseen++;miss=true}
   if(w[i]===w[i-1]){stats.repeats++;any=true}
  }
  if(miss)stats.newWords++;
  if(any)stats.repeatWords++;
 }
 stats.oracleFloor=Math.min(...counts.slice(0,2))+Math.min(...counts.slice(2));
 if(3072-stats.all!==g.grades['16'].live.bits)throw Error('count');
 return stats;
}
module.exports={diagnosis};
