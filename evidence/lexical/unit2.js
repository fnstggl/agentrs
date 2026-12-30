'use strict';
const C=require('./compress'),F=require('./fork'),{rng,run,blank}=require('./editor');
const assert=require('node:assert/strict');
const rand=rng(107),index=n=>Math.floor(n*rand());
let splits=0,cuts=0;
for(let i=0;i<100;i++){
 const n=1+index(8),g={size:n,dest:Array.from({length:6*n},()=>index(n)),emit:Array.from({length:6*n},()=>index(2))};
 const rows=Array.from({length:8},()=>{
  const w=Array.from({length:12},()=>index(6)).join('');
  return [w,run(g,w)];
 });
 const a=C.infer(rows,null,C.meter());
 const p=F.request(a,rows,new Set(rows.map(r=>r[0])),blank(),F.meter());
 if(!p)continue;
 const {w,at,predictions}=p.offer;
 // A correct targeted answer followed by an unrelated wrong forecast
 // must still establish a permanent separation.
 const bits=[...predictions[1]];
 if(at===11)continue;
 bits[11]=String(1-(+bits[11]));
 const y=bits.join('');
 const cert=C.certificate(a,rows,p.offer,y);
 rows.push([w,y]);
 const b=C.infer(rows,a,C.meter());
 C.verify(b,cert);splits++;
 if(C.sever(b,cert))cuts++;
 assert.throws(()=>C.verify(a,cert),/lost/);
}
console.log({splits,cuts});
