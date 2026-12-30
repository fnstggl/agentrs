'use strict';
const {Counter,walk}=require('./counter'),assert=require('node:assert/strict');
// Correctness of persistent search conditioned on new evidence, including
// when the first search was suspended with many unvisited siblings.
let seed=91281;
function r(n){seed=(1664525*seed+1013904223)>>>0;return Math.floor(seed*n/4294967296)}
let checks=0,censored=0;
function expand(pool){
 const keys=new Set();
 for(const t of pool.live){
  function visit(j,a){
   if(j===t.length){keys.add(a);return}
   if(t[j]>=0)visit(j+1,a+t[j]);
   else for(let z=0;z<pool.m.k;z++)visit(j+1,a+z);
  }
  visit(0,'');
 }
 return keys;
}
for(let trial=0;trial<100;trial++){
 const k=trial%2?2:3,d=trial%2?2:1,alphabet=2,n=k*d*alphabet;
 const m={k,alphabet,table:Array.from({length:d*alphabet},()=>r(d)),
          emit:Array.from({length:n},()=>r(2))};
 const target=Array.from({length:n},()=>r(k)),solver=new Counter(m);
 const rows=[];
 for(let j=0;j<4;j++){
  const w=Array.from({length:6},()=>r(2)).join('');
  const row=[w,walk(m,target,w)];
  solver.add([row]);rows.push(row);
  if(j===0){if(solver.extend(3)==='paused')censored++;continue}
  assert.equal(solver.extend(10000),'complete');
  const other=new Counter(m);
  other.add(rows.slice().reverse());assert.equal(other.extend(10000),'complete');
  const expected=new Set();
  for(let i=0;i<k**n;i++){
   const dest=i.toString(k).padStart(n,'0');
   if(rows.every(([x,y])=>walk(m,[...dest].map(Number),x)===y))expected.add(dest);
  }
  assert.deepEqual(expand(solver),expected);
  assert.deepEqual(expand(other),expected);checks++;
 }
}
console.log({checks,censored});
