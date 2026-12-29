'use strict';
const fs=require('node:fs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),C=require('./clean_read.cjs');
function read(){
 const data=T.ar(32,i=>fs.readFileSync(__dirname+'/rival_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
 if(data.length!==192||data.some((h,i)=>h.i!==107000+i||h.out.length!==2))throw Error('panel');
 return data;
}
function audit(data){
 const pair=C.compare(data.length,107220),methods=['base','variance','fixed','cross','blind','early','learn','stop','halt'];
 const report={},raw={},diff={};
 for(const k of methods){
   const path=data.flatMap(h=>h.out),loss=v=>v.result[v.pick[k]].loss;
   const a=raw[k]=[0,1].map(j=>data.map(h=>P.avg(h.out.map(v=>loss(v)[j]))));
   report[k]={mean:a.map(P.avg),byShape:[0,1].map(j=>a.map(x=>P.avg(x.filter((_,i)=>i%2===j)))),
     asked:path.filter(v=>v.pick[k]>=0).length,changed:path.filter(v=>v.pick[k]!==v.pick.base).length,
     changedTree:path.filter(v=>JSON.stringify(v.result[v.pick[k]].tree)!==JSON.stringify(v.result[v.pick.base].tree)).length,
     success:path.filter(v=>loss(v)[0]<=.01).length,fail:path.filter(v=>loss(v)[0]>.1).length};
 }
 const gap=(a,b)=>raw[a].map((x,j)=>pair(x.map((v,i)=>v-raw[b][j][i])));
 for(const k of methods)if(k!=='learn')diff[k]=gap(k,'learn');
 const other={fixed:gap('base','fixed'),baseStop:gap('base','stop'),haltStop:gap('halt','stop')};
 const ok=k=>diff[k].every(v=>v.passed);
 return {report,diff,other,learn:['base','variance','fixed','cross','blind','early'].every(ok),
     ms:data.reduce((s,v)=>s+v.ms,0),unique:data.flatMap(h=>h.out).reduce((s,v)=>s+Object.keys(v.result).length-1,0)};
}
module.exports={read,audit};
if(require.main===module)console.log(JSON.stringify(audit(read()),null,2));
