'use strict';
const R=require('./transit_read.cjs'),P=require('./prior.cjs');
function analyze(H){
 const keys=['corner','smooth'],gap=R.compare(H.length,83751);
 function panel(kk,tasks){
   const samples=(name,t)=>H.map(h=>P.avg(kk.map(k=>P.avg(tasks.map(q=>h.data[k].record[q].loss[t][name])))));
   const out={};
   for(const t of ['early','late','repeat']){
     const rows=out[t]={};
     for(const arm of ['original','full','plain','robust','trim','active_plain','active_robust','active_trim']){
       const x=samples(arm,t),z=samples(arm.startsWith('active_')?'active_robust':'robust',t);
       rows[arm]={mean:P.avg(x),gap:gap(x,z)};
     }
   }
   const d=(a,b)=>a.map((v,i)=>v-b[i]);
   const g=name=>d(samples(name,'early'),samples(name,'late'));
   out.newVsReplay=gap(samples('robust','repeat'),samples('robust','late'));
   out.growth=gap(g('robust'),g('plain'));
   out.direct=gap(samples('active_robust','late'),samples('robust','late'));
   return out;
 }
 const related=['familiar','changed'],a=panel(keys,related),corner=panel(['corner'],related),smooth=panel(['smooth'],related);
 const stable=panel(keys,['stable']),misleading=panel(keys,['misleading']);
 const pass=(names)=>['early','late'].every(t=>names.every(n=>a[t][n].gap.positive));
 const protectedGroups=[stable,misleading].every(p=>['early','late'].every(t=>p[t].plain.gap.lo>-.005));
 const transfer=pass(['plain','trim','original','full'])&&protectedGroups&&[corner,smooth].every(p=>p.late.plain.gap.mean>0);
 const paths=H.flatMap(h=>keys.flatMap(k=>Object.values(h.data[k].record)));
 const work=paths.flatMap(r=>Object.values(r.diag).flat()).reduce((n,d)=>n+d.work,0);
 return {n:H.length,ms:H.reduce((s,h)=>s+h.ms,0),work,transfer,protectedGroups,activeRepair:pass(['active_plain','active_trim']),
   growth:a.newVsReplay.positive&&a.growth.positive,related:a,corner,smooth,stable,misleading};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('adapt',5100)),null,2));
