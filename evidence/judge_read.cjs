'use strict';
const R=require('./transit_read.cjs'),P=require('./prior.cjs'),{arms}=require('./judge_panel.cjs');
function analyze(H){
 const gap=R.compare(H.length,83751),mean=P.avg;
 const keys=['corner','smooth'],kinds=['familiar','changed','misleading','stable'];
 const result={n:H.length,ms:H.reduce((v,h)=>v+h.ms,0),choices:{},tests:{}};
 for(const key of keys){
   const v=H.map(h=>h.data[key].active.choices);
   result.choices[key]={revised:v.filter(c=>c.agent==='full').length,vsBlind:v.filter(c=>c.agent!==c.blind).length,
     vsCross:v.filter(c=>c.agent!==c.cross).length,vsDirect:v.filter(c=>c.agent!==c.direct).length};
 }
 for(const key of ['both',...keys])for(const kind of ['related','misleading','stable']){
   const ks=key==='both'?keys:[key],tasks=kind==='related'?kinds.slice(0,2):[kind];
   const out=result.tests[key+'_'+kind]={};
   for(const t of [0,1]){
     const losses={},summary={};
     for(const arm of arms)for(const name of ['original','full','blind','mix','oracle',...(arm==='plain'?[]:['agent','direct','cross'])]){
       losses[arm+'_'+name]=H.map(h=>mean(ks.map(k=>{
         const {record,choices}=h.data[k][arm];
         const score=n=>mean(tasks.map(q=>n==='mix'?record[q].mix[t]:record[q][n].loss[t]));
         return name==='oracle'?Math.min(score('full'),score('original')):score(choices[name]||name);
       })));
     }
     for(const [name,z] of Object.entries(losses)){
       summary[name]={loss:mean(z),gap:gap(z,losses.active_agent)};
     }
     out[t?'32':'16']=summary;
   }
 }
 const primary=result.tests.both_related;
 const wins=names=>names.every(name=>Object.values(primary).every(x=>x[name].gap.positive));
 result.feedback=wins(['active_blind','active_cross']);
 result.select=result.feedback&&wins(['active_original','active_full','active_direct','active_mix']);
 result.design=wins(['random_agent','random_direct','plain_original','plain_full','plain_mix']);
 result.protection=['corner','smooth'].every(k=>['stable','misleading'].every(q=>
   Object.values(result.tests[k+'_'+q]).every(x=>x.plain_original.gap.lo>-.005)));
 result.pass=result.select&&result.design&&result.protection;
 return result;
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('judge',4100)),null,2));
