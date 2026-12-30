'use strict';
const fs=require('fs'),assert=require('assert/strict');
const {donors}=require('./donors'),{panel}=require('./panel');
const strip=r=>JSON.parse(JSON.stringify(r,(k,v)=>k==='us'?undefined:v));
const records=Array.from({length:10},(_,i)=>fs.readFileSync(__dirname+'/raw'+i+'.jsonl','utf8').trim().split('\n').map(l=>JSON.parse(l))).flat();
const practices=[];
for(let id=101;id<=108;id++){
 const d=donors(id);
 assert.deepEqual(strip(d),strip(records[id-101].training));
 practices.push(d);
}
for(let r of records.slice(8)){
 const i=r.id-101;
 const again=panel(r.id,practices[i],practices[(i+1)%8],r.kind);
 assert.deepEqual(strip(again),strip(r));
}
console.log('All eight training histories and 32 recipient records match, excluding elapsed CPU fields.');
