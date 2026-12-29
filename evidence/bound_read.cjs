'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
const avg=P.avg;
function panel(rows,first){
 assert.deepEqual(rows.map(r=>r.id),ar(64,i=>first+i));
 const rng=P.rng(194361),draws=ar(10000,()=>ar(64,i=>8*Math.floor(rng()*8)+i%8));
 function difference(x,y){
   const d=x.map((z,i)=>z-y[i]);
   assert.ok(d.every(Number.isFinite));
   const sorted=draws.map(ids=>avg(ids.map(i=>d[i]))).sort((a,b)=>a-b);
   return {gain:avg(d),relative:avg(d)/avg(x),interval:[sorted[250],sorted[9749]],
     better:d.filter(z=>z>1e-12).length,worse:d.filter(z=>z< -1e-12).length,withoutBest:(avg(d)*64-Math.max(...d))/63};
 }
 const ans={first,learnMs:rows.reduce((s,r)=>s+r.learnMs,0),totalMs:rows.reduce((s,r)=>s+r.ms,0)};
 ans.times=Object.fromEntries(Object.keys(rows[0].times).map(k=>[k,avg(rows.map(r=>r.times[k]/3))]));
 for(const [family,set] of [['supported',[0,1]],['unrelated',[2]]]){
    const arms=ans[family]={};
    const val=(k,j)=>rows.map(r=>avg(set.map(name=>r.arms[name][k][j])));
    for(const k of Object.keys(rows[0].arms[0])){
       const loss=ar(2,i=>avg(val(k,i)));
       const vs=ar(2,i=>difference(val(k,i),val('joint',i)));
       arms[k]={loss,exact:avg(val(k,2)),vs};
    }
    ans[family+'MatchedOverGroup']=ar(2,i=>difference(val('group',i),val('matched',i)));
 }
 const test=names=>names.every(k=>ans.supported[k].vs.every(v=>v.interval[0]>0));
 ans.noHarm=ans.unrelated.group.vs.every(v=>v.interval[0]>-.01);
 ans.acquisition=test(['group','passive','blind','timing'])&&ans.supported.group.vs[0].relative>=.2&&ans.noHarm;
 ans.planning=test(['matched']);ans.replanning=test(['fixed','forecast']);ans.switch=test(['switch']);
 ans.changed=rows.flatMap(r=>r.log).filter(x=>JSON.stringify(x.second)!==JSON.stringify(x.trace[1].x)).length;
 ans.silent=ar(2,i=>rows.flatMap(r=>r.log).filter(x=>x.trace[i].x[12]===0).length);
 return ans;
}
if(require.main===module){
 const all=ar(8,i=>A.read('bound_data_'+i+'.jsonl')).flat();
 console.log(JSON.stringify([panel(all.slice(0,64),27100),panel(all.slice(64),28100)],null,1));
}
module.exports={panel};
