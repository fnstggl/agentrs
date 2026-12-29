'use strict';
const L=require('./value_live.cjs'),A=require('./internal_panel.cjs'),U=require('./value_trust.cjs'),
 P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),F=require('./value_practice.cjs'),assert=require('node:assert/strict'),
 W=require('./value_weights.json');
function grade(p,w,r){
 const X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
 const loss=(g,ids)=>P.avg(U.fit(g,ids.map(j=>X[j]),ids.map(j=>Y[j]),w.query).map((a,i)=>(a-w.truth[i])**2));
 const values={};
 for(const [n,s] of Object.entries(r.snapshots)){
    const ids=ar(8).concat(r.trace.slice(0,+n).map(q=>8+q[0]));
    values[n]=[loss(s.chosen,ids),loss(s.chosen,ar(32)),loss(s.committed,ids),loss(s.committed,ar(32))];
 }
 return values;
}
function experiment(h,policies,stress=false,dump=false){
 const start=Date.now(),{cases,p,models}=F.env(h);
 const results={id:h.id},data={p,models};
 const w=stress?cases[1]:cases[0];
 for(const [k,spec] of Object.entries(policies)){
   const [policy,lock,stop]=spec;
   const r=L.acquire(data,j=>w.replies[j],policy,lock,8,stop);
   const score=grade(p,w,r);
   results[k]={score,signals:r.snapshots[4].signals,ids:r.trace.map(a=>a[0])};
   if(dump&&k==='live'){
      const ids=r.trace.map(a=>a[0]);
      const other=L.acquire(data,j=>cases[2].replies[j],policy,ids);
      const back=L.acquire(data,j=>w.replies[j],policy,ids);
      assert.deepEqual(r,back);
      assert.deepEqual(score,grade(p,w,back));
      results.cross={score:grade(p,w,other)};
      results.trace=r.trace;results.decisions=r.decisions;
   }
 }
 return {...results,ms:Date.now()-start};
}
function policies(w=W){
 return {live:[w.full.linear],immediate:[w.full.immediate],persistent:[w.full.persistent],root:[w.full.root],
    blind:[w.full.blind],early:[w.early.linear],fixed:['fixed'],entropy:['entropy'],impact:['impact'],
    variance:['variance'],reduction:['reduction'],upfront:[w.full.linear,'upfront']};
}
module.exports={grade,experiment,policies};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(experiment(h,policies())));
