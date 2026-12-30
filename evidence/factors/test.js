'use strict';
const assert=require('node:assert/strict');
const E=require('./extract'),S=require('./search'),{random,stream}=require('../latent_lab/host');
const r=random(1978);
let checks=0;
for(const m of [3,9,31,32,33,63,64,65]){
 for(let pass=0;pass<4;pass++){
  const lib=Array.from({length:m},()=>({d:3,table:Array.from({length:18},()=>r(3))}));
  const rows=Array.from({length:pass+1},()=>[stream(r,12),Array.from({length:12},()=>r(2)).join('')]);
  const data=S.encode(lib,rows,S.stats());
  for(let n=1;n<=3;n++){
   const expected=[];
   function test(a,start){
    if(a.length===n){
     if(S.shape(lib,a,data,S.stats()))expected.push(a);
     return;
    }
    for(let b=start;b<m;b++)test([...a,b],b+1);
   }
   test([],0);
   const out=S.enumerate(lib,data,S.stats(),n,n,100000);
   assert.deepEqual(out.choices,expected);checks++;
  }
 }
}
console.log({checks});
const P=require('./product'),V=require('../latent_lab/vm'),G=require('../latent_lab/grow');
for(let n of [1,2,3]){
 for(let j=0;j<8;j++){
  const modules=Array.from({length:n},()=>({d:3,table:Array.from({length:18},()=>r(3))}));
  const model={modules,output:Array.from({length:3**n},()=>r(2)),missing:[]};
  const q=V.runner(P.compile(model)),p=V.runner(P.compile(model,'sham')),g=P.machine(model);
  for(let i=0;i<16;i++){
   const w=stream(r,24);
   assert.equal(q(w),G.run(g,w).bits);assert.equal(p(w),q(w));
  }
 }
}
console.log('384 recurrence and sham checks');
