'use strict';
const assert=require('node:assert/strict'),F=require('./end_fit.cjs'),E=require('./end_action.cjs'),A=require('./internal_panel.cjs'),
 P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),avg=P.avg;
const records=ar(6,i=>A.read('end_forks_'+i+'.jsonl')).flat();
assert.deepEqual(F.train(records),require('./end_weights.json'));
const folds=ar(12,j=>records.filter((r,i)=>(i>>3)!==j));
const table=[];
for(const [index,data] of folds.entries()){
 const end=F.fit(data,12),instant=F.fit(data,11);
 for(const h of records.slice(index*8,index*8+8))for(const {t,scores} of h.rows){
    const items=scores.map(z=>({f:z.slice(1,11)}));
    const sample=k=>scores[E.pick(items,k,t)];
    const choice=sample(end),short=sample(instant);
    const target=scores.map(z=>z[12]);
    table.push({t,optimal:Math.min(...target),mean:avg(target),end:choice[12],instant:short[12],wire:sample('wire')[12],clean:sample('clean')[12],
      changed:+(choice[0]!==short[0]),acc:+(choice[12]===Math.min(...target)),wireAcc:+(sample('wire')[12]===Math.min(...target))});
 }
}
const result=ar(4,i=>Object.fromEntries(Object.keys(table[0]).map(k=>[k,avg(table.filter(r=>r.t===i).map(v=>v[k]))])));
const meanBase=avg(records.map(h=>h.ms));
assert.equal(E.distance([1,-1],[-1,1],.1,.1,E.len([1,-1],.1),E.len([-1,1],.1))<1e-12,true);
console.log(JSON.stringify({result,meanBase},null,1));
