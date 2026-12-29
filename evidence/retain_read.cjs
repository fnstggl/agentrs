'use strict';
const T=require('./temporal.cjs'),R=require('./transit_read.cjs'),P=require('./prior.cjs');
const names=['one','two','four','eight','cold'];
function analyze(H){
 const gap=R.compare(96,331705);
 function panel(keys){
   const report={},contrast={};
   for(const [i,name] of names.entries()){
     const get=f=>H.map(h=>P.avg(keys.map(k=>f(h.record[k]))));
     const loss=(r,a)=>i===4?r.arms[a].stages[3].cold:r.arms[a].stages[i].loss;
     const d={prefix:get(r=>r.no)};
     for(const key of ['joint','map','hardTree','hardScale','keep','half'])d[key]=get(r=>loss(r,'learn')[key]);
     for(const key of ['old','early','grid'])d[key]=get(r=>loss(r,key).joint);
     report[name]=Object.fromEntries(Object.entries(d).map(([k,v])=>[k,P.avg(v)]));
     contrast[name]=Object.fromEntries(Object.keys(d).filter(k=>k!=='joint').map(k=>[k,gap(d[k],d.joint)]));
   }
   return {report,contrast};
 }
 const familiar=panel(['familiar']),changed=panel(['changed']),shared=panel(['familiar','changed']),
   misleading=panel(['misleading']),stable=panel(['stable']),overall=panel(['familiar','changed','misleading','stable']);
 const q=shared.contrast;
 const first=['prefix','map','half','hardTree'].every(a=>q.one[a].positive)&&
    [familiar,changed].every(z=>z.contrast.one.prefix.mean>0);
 const scale=q.one.hardScale.positive,practice=q.one.old.positive&&q.one.early.positive;
 const sustained=['two','eight','cold'].every(k=>q[k].map.positive&&q[k].prefix.positive);
 const safe=[misleading,stable].every(z=>['one','eight','cold'].every(k=>z.contrast[k].old.lo>-.005));
 return {familiar,changed,shared,misleading,stable,overall,first,scale,practice,sustained,safe,
    times:T.ar(2,i=>H.reduce((s,h)=>s+h.times[i],0))};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('retain',1100)),null,2));
