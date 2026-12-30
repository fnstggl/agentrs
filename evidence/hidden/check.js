'use strict';
const R=require('./refine'),S=require('./solver'),assert=require('node:assert/strict');
const {run}=require('../latent_lab/grow');
let seed=27;
function pick(n){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed*n/4294967296)}
let conflicts=0,decided=0;
for(let j=0;j<2000;j++){
 const d=1+pick(3),mod={d,table:Array.from({length:6*d},()=>pick(d))};
 const k=1+pick(3),m={mod,k,edge:Array.from({length:6*d*k},()=>pick(2*k))},g=S.machine(m);
 const rows=Array.from({length:6},()=>{
  const w=Array.from({length:4},()=>pick(3)).join('');
  return [w,run(g,w).bits];
 });
 if(j%2){
  const w=rows[0][0];
  if(rows.slice(1).some(r=>r[0]===w))continue;
  rows[0][1]=rows[0][1].slice(0,-1)+(1-rows[0][1][3]);
 }
 const t=R.tape(rows),b=S.meter();
 const a=R.search(mod,t,R.locate(mod,t),k,500,R.meter());
 const other=S.solve(mod,S.encode(mod,rows,b),k,500,b);
 if(a!==null&&other!==null){assert.equal(!!a,!!other);decided++;if(!a)conflicts++}
 if(a)for(let [w,y] of rows)assert.equal(run(S.machine(a),w).bits,y);
 if(!(j%2))assert.notEqual(a,false);
}
console.log({decided,conflicts});
