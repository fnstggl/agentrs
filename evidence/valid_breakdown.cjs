'use strict';
// Decompose error by whether the exact intervention was rejected.
// This is post-treatment stratification, not a causal comparison of groups.
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
const ck=A.read('valid_check.jsonl'),data=ar(8,i=>A.read('valid_data_'+i+'.jsonl')).flat();
const out=[];
for(const start of [0,64])for(const foreign of [false,true])for(const reject of [false,true]){
 const rows=data.slice(start,start+64).flatMap((h,j)=>h.logs.map((l,i)=>({...l,i,a:h.arms[i],truth:ck[start+j].checks[i]}))).filter(x=>(x.i===2)===foreign&&x.reject===reject);
 const avg=f=>P.avg(rows.map(f));
 out.push({start,foreign,reject,n:rows.length,actuallyEqual:rows.filter(x=>x.truth.trueInvariant).length,
   probability:avg(r=>r.prior),soft:avg(r=>r.a.noAudit[0]),free:avg(r=>r.a.alwaysFree[0]),gainFromRemovingRule:avg(r=>r.a.noAudit[0]-r.a.alwaysFree[0])});
}
console.log(JSON.stringify(out,null,1));
