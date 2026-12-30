'use strict';
const assert=require('node:assert/strict');
const S=require('./solver'),{run}=require('../latent_lab/grow');
const m={d:1,table:Array(6).fill(0)};
const a=[['00','01']],b=[['00','00'],['01','11']];
for(let [rows,k,cap,out] of [[a,1,10,false],[a,2,1,null],[b,2,10,false]]){
 const bill=S.meter();assert.equal(S.solve(m,S.encode(m,rows,bill),k,cap,bill),out);
}
// Compare two-state feasibility with brute force on every possible answer
// for three overlapping words. The other four symbols are never observed.
for(let mask=0;mask<512;mask++){
 const y=mask.toString(2).padStart(9,'0');
 const rows=['001','011','110'].map((w,i)=>[w,y.slice(3*i,3*i+3)]);
 let feasible=false;
 for(let j=0;j<256&&!feasible;j++){
  feasible=rows.every(([w,y])=>{
   let z=0;
   for(let i=0;i<3;i++){
    const e=(j>>(2*(2*z+(+w[i]))))&3;
    if((e&1)!==+y[i])return false;
    z=e>>1;
   }
   return true;
  });
 }
 const bill=S.meter(),f=S.solve(m,S.encode(m,rows,bill),2,1000,bill);
 assert.equal(!!f,feasible);assert.notEqual(f,null);
 if(f)for(let [w,y] of rows)assert.equal(run(S.machine(f),w).bits,y);
}
console.log('512 feasibility checks, contradiction and cutoff tests passed');
