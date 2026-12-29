'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
const avg=P.avg;
function panel(rows,first){
 assert.deepEqual(rows.map(r=>r.id),ar(48,i=>first+i));
 const rng=P.rng(204691),draws=ar(10000,()=>ar(48,i=>8*Math.floor(rng()*6)+i%8));
 function difference(x,y){
   const d=x.map((z,i)=>z-y[i]);
   assert.ok(d.every(Number.isFinite));
   const sorted=draws.map(ids=>avg(ids.map(i=>d[i]))).sort((a,b)=>a-b);
   return {gain:avg(d),relative:avg(d)/avg(x),interval:[sorted[250],sorted[9749]],
     better:d.filter(z=>z>1e-12).length,worse:d.filter(z=>z< -1e-12).length,withoutBest:(avg(d)*48-Math.max(...d))/47};
 }
 const labels=['old','alternative','unrelated'];
 const ans={first,fitMs:rows.reduce((s,r)=>s+r.fitMs,0),totalMs:rows.reduce((s,r)=>s+r.ms,0)};
 for(const [family,set] of [['supported',labels.slice(0,2)],['unrelated',['unrelated']]]){
    const arms=ans[family]={};
    const val=(k,j)=>rows.map(r=>avg(set.map(name=>r[name][k][j])));
    for(const k of Object.keys(rows[0].old).filter(k=>!['trace','graph'].includes(k))){
       const loss=ar(5,i=>avg(val(k,i)));
       const vs=ar(5,i=>difference(val(k,i),val('full',i)));
       arms[k]={loss,vs};
    }
    ans[family+'Fewer']=difference(val('passive',2),val('full',1));
 }
 ans.recovery=Object.fromEntries(Object.keys(rows[0].quality).map(k=>[k,ar(3,j=>avg(rows.map(r=>r.quality[k][j])))]));
 ans.byRule=labels.map(name=>ar(5,i=>avg(rows.map(r=>r[name].full[i]))));
 ans.twinsDifferent=rows.filter(r=>r.old.graph[2]!==r.alternative.graph[2]&&r.old.graph[2]>=0&&r.alternative.graph[2]>=0).length;
 const test=names=>names.every(k=>[2,3].every(i=>ans.supported[k].vs[i].interval[0]>0));
 ans.noHarm=[2,3].every(i=>ans.unrelated.one.vs[i].interval[0]>-.01);
 ans.reuse=test(['one','removed','cross','exchange'])&&ans.supported.one.vs[2].relative>=.2&&ans.noHarm;
 ans.iteration=test(['first','random']);ans.practice=test(['early','replay']);ans.acquisition=test(['passive','blind']);
 return ans;
}
if(require.main===module){
 const all=ar(6,i=>A.read('group_data_'+i+'.jsonl')).flat();
 console.log(JSON.stringify([panel(all.slice(0,48),25100),panel(all.slice(48),26100)],null,1));
}
module.exports={panel};
