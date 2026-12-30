'use strict';
// Post-hoc sufficiency falsifier. Does an elementary choice from only
// the first teacher supply enough structure on the same recipient tape?
const fs=require('fs'),{induce}=require('./study');
const rows=Array.from({length:10},(_,i)=>fs.readFileSync(__dirname+'/raw'+i+'.jsonl','utf8').trim().split('\n').map(l=>JSON.parse(l))).flat();
for(let r of rows.slice(8)){
 const d=rows[r.id-101].training.active[0];
 const candidates=d.learned.map(([k])=>k);
 const variety=k=>new Set(k.split('/')).size;
 candidates.sort((a,b)=>variety(b)-variety(a)||(a<b?-1:1));
 const bank=candidates.slice(0,1);
 const fit=induce(bank,r.data.slice(0,16));
 console.log(JSON.stringify({id:r.id,kind:r.kind,bank,words:96+d.log.length,same:fit.raw===r.raw.live,fit}));
}
