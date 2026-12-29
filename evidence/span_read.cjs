'use strict';
const R=require('./transit_read.cjs'),P=require('./prior.cjs');
function analyze(H){
 const gap=R.compare(96,83751);
 function panel(key,keys){
   const report={},d={};
   for(const a of ['original','full','fixed']){
     const collect=f=>H.map(h=>P.avg(keys.map(k=>f(h.data[key].record[k][a]))));
     const raw=[0,1,2,3,4].map(i=>collect(r=>r.loss[i])),cold=collect(r=>r.cold);
     d[a]={eight:raw[4],cold,average:collect(r=>P.avg(r.loss.slice(1)))};
     report[a]={loss:raw.map(P.avg),average:P.avg(d[a].average),cold:P.avg(cold)};
   }
   function compare(a,t){
     const v=d.original[t],w=d[a][t],r=gap(v,w),g=v.map((x,i)=>x-w[i]).sort((a,b)=>a-b);
     return {...r,trim:P.avg(g.slice(0,-3)),median:(g[47]+g[48])/2,
       wins:g.filter(x=>x>1e-12).length,ties:g.filter(x=>Math.abs(x)<=1e-12).length};
   }
   return {report,...Object.fromEntries(['full','fixed'].map(a=>[a,Object.fromEntries(['average','eight','cold'].map(j=>[j,compare(a,j)]))]))};
 }
 const out={};
 for(const key of ['corner','smooth']){
   const related=panel(key,['familiar','changed']),stable=panel(key,['stable']),misleading=panel(key,['misleading']);
   const safe=[stable,misleading].every(s=>Object.values(s.full).every(v=>v.lo>-.005));
   const passes=safe&&['full','fixed'].every(a=>['eight','cold'].every(j=>{
     const v=related[a][j];return v.positive&&v.trim>0&&v.median>0;
   }));
   out[key]={related,stable,misleading,safe,passes};
 }
 return {...out,replication:out.corner.passes&&out.smooth.passes,ms:H.reduce((s,h)=>s+h.ms,0)};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('span',3100)),null,2));
