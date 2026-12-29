'use strict';
const fs=require('node:fs'),P=require('./prior.cjs'),assert=require('node:assert/strict');
const ar=(n,f)=>Array.from({length:n},(_,i)=>f(i));
function read(f){return fs.readFileSync(f,'utf8').trim().split('\n').map(x=>JSON.parse(x))}
const avg=P.avg;
function results(fixed,live){
 const keys=['related','foreign'];
 const lookup=new Map(fixed.map(q=>[q.id,q]));
 assert.equal(lookup.size,192);
 for(const row of require('./overlap_data.json'))for(const k of keys){
   assert.ok(Math.abs(row[k].restart-lookup.get(row.id)[k].lossOld)<1e-10);
 }
 const panels=[];
 for(const [j,first] of [16132,17132].entries()){
   const ids=ar(64,i=>first+i),F=ids.map(id=>lookup.get(id)),L=live.slice(j*64,j*64+64);
   assert.deepEqual(L.map(v=>v.id),ids);
   const rand=P.rng(421049),ix=Uint8Array.from({length:640000},(_,i)=>8*Math.floor(rand()*8)+i%8);
   function diff(a,b){
     const x=a.map((s,i)=>s-b[i]),t=new Float64Array(10000);
     assert.ok(a.concat(b).every(Number.isFinite));
     for(let i=0,k=0;i<t.length;i++){
       let v=0;for(let j=0;j<64;j++)v+=x[ix[k++]];
       t[i]=v/64;
     }
     t.sort();
     return {control:avg(a),loss:avg(b),gain:avg(x),relative:avg(x)/avg(a),interval:[t[250],t[9749]],
       improved:x.filter(v=>v>1e-12).length,hurt:x.filter(v=>v< -1e-12).length,
       withoutBest:(avg(x)*64-Math.max(...x))/63};
   }
   const panel={first,liveMs:L.reduce((s,q)=>s+q.related.ms+q.foreign.ms,0)};
   for(const label of [...keys,'both']){
     const K=label==='both'?keys:[label],all=F.flatMap(v=>K.map(k=>v[k]));
     const vals=(R,f)=>R.map(v=>avg(K.map(k=>f(v[k]))));
     const count=f=>all.filter(f).length;
     const passive=diff(vals(F,v=>v.lossOld),vals(F,v=>v.lossNew));
     const active={},treat=(k,a,b)=>active[k]=diff(vals(L,a),vals(L,b));
     for(const n of ['first','four','late']){
       treat('old_'+n,v=>v.old[n],v=>v.proper[n]);
       treat('blind_'+n,v=>v.blind[n],v=>v.proper[n]);
     }
     treat('cross_four',v=>v.proper.cross,v=>v.proper.four);
     treat('cross_late',v=>v.proper.crossLate,v=>v.proper.late);
     treat('originalPurchases',v=>v.old.four,v=>v.old.other);
     treat('correctedPurchases',v=>v.proper.other,v=>v.proper.four);
     treat('restart',v=>v.proper.oldRestart,v=>v.proper.restart);
     treat('freezeVsRestart',v=>v.proper.late,v=>v.proper.restart);
     panel[label]={passive,active,changes:count(x=>x.previous!==x.corrected),
       cases:all.length,oldExact:count(x=>x.target===x.previous),newExact:count(x=>x.target===x.corrected),
       lost:count(x=>x.target===x.previous&&x.previous!==x.corrected),absent:count(x=>x.target<0),
       changedLive:L.flatMap(v=>K.map(k=>v[k])).filter(v=>v.proper.id!==v.old.id).length,
       pass:passive.interval[0]>0,material:passive.interval[0]>0&&passive.relative>=.10,
       livePass:['old','blind','cross'].every(k=>['four','late'].every(n=>active[k+'_'+n].interval[0]>0))};
   }
   panels.push(panel);
 }
 return {replicated:128,example:lookup.get(16123).foreign,panels};
}
if(require.main===module){
 const fixed=read('density_fixed.jsonl'),live=[0,1,2,3].flatMap(i=>read('density_active_'+i+'.jsonl'));
 console.log(JSON.stringify(results(fixed,live),null,1));
}
module.exports={results};
