'use strict';
const P=require('./sqlite_policy.cjs'),A=require('node:assert/strict');
function panel(raw){
 const model=P.build(raw.queries,raw.base);
 const rows=raw.targets.map(({seed,profile,shift,work})=>{
   // Shared random order seed for the passive policy only. There is no
   // dependence on test database metadata in the fitted procedure.
   const out={seed,profile,shift},oracle=Array.from({length:32},(_,i)=>Math.min(work[48+i*2],work[49+i*2])).reduce((s,v)=>s+v,0);
   for(const name of P.names){
     const used=new Set(),buy=j=>{
        if(!Number.isInteger(j)||j<0||j>=48||used.has(j)||used.size>=8)throw Error('bad purchase');
        used.add(j);return work[j];
     };
     const start=Date.now(),{taken,replies,decisions}=model.run(name,buy,271843+rowsSeen++);
     const ms=Date.now()-start;
     A.equal(used.size,8);
     const regret={},spent={};
     for(const [n,v] of Object.entries(decisions)){
       const paid=v.reduce((s,r,i)=>s+work[48+i*2+r],0);
       regret[n]=paid/oracle-1;
       spent[n]=replies.slice(0,+n).reduce((s,r)=>s+r,0);
     }
     out[name]={taken,ms,regret,spent};
   }
   A.equal(out.guess.taken[0],out.relation.taken[0]);
   return {...out,oracle};
 });
 return rows;
}
let rowsSeen=0;
if(require.main===module)for(const row of panel(require('./'+process.argv[2])))console.log(JSON.stringify(row));
module.exports={panel};
