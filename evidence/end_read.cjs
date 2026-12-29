'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
const avg=P.avg;
function summarize(rows,first){
 assert.deepEqual(rows.map(q=>q.id),ar(64,i=>first+i));
 const rng=P.rng(815137),draws=ar(10000,()=>ar(64,i=>8*Math.floor(rng()*8)+i%8));
 function compare(d){
   assert.ok(d.every(Number.isFinite));
   const q=draws.map(ids=>avg(ids.map(j=>d[j]))).sort((x,y)=>x-y);
   return {gain:avg(d),ci:[q[250],q[9749]],improved:d.filter(t=>t>1e-12).length,hurt:d.filter(t=>t< -1e-12).length,
    leaveBestOut:(avg(d)*64-Math.max(...d))/63};
 }
 const labels=['related','foreign'],both=rows.flatMap(r=>labels.map(k=>r[k]));
 const out={first,ms:rows.reduce((s,q)=>s+q.ms,0),arms:{}};
 const contrast=(a,b)=>compare(rows.map(r=>avg(labels.map(k=>a(r[k])-b(r[k])))));
 for(const k of Object.keys(both[0]).filter(k=>k!=="crossed")){
    const losses=ar(4,j=>avg(both.map(r=>r[k][j])));
    const delta=ar(4,j=>contrast(q=>q[k][j],q=>q.end[j]));
    out.arms[k]={losses,delta,exact:both.filter(r=>r[k][4]).length,graphChanges:both.filter(r=>r[k][5]!==r.end[5]).length,
      recipient:labels.map(l=>avg(rows.map(q=>q[l][k][1]))),earlyActionChanges:both.filter(r=>r[k][6][0]!==r.end[6][0]).length};
 }
 for(const [k,name,index,j] of [['cross','end',7,1],['cross32','end',8,2],['passive8','passive',7,1],['passive8Late','passive',8,2],['restart32','end',9,2]]){
   out[k]={mean:avg(both.map(r=>r[name][index])),...contrast(r=>r[name][index],r=>r.end[j])};
 }
 out.cross28={mean:avg(both.map(r=>r.crossed)),...contrast(r=>r.crossed,r=>r.end[3])};
 const beats=k=>[1,3].every(j=>out.arms[k].delta[j].ci[0]>0);
 out.gain=beats('instant');out.practice=beats('short');out.fewer=out.passive8.ci[0]>0;
 out.replace=out.gain&&['wire','impact','clean','hybrid','variance','local','direct','blind','priorBlind','guess'].every(beats)
   &&out.cross28.ci[0]>0&&out.cross.ci[0]>0&&out.cross32.ci[0]>0&&out.arms.wire.delta[1].gain>=.1*out.arms.wire.losses[1];
 return out;
}
if(require.main===module){
 const all=ar(8,i=>A.read('end_data_'+i+'.jsonl')).flat();
 const sources=A.read('end_sources.jsonl');
 const crossed=all.map((row,i)=>require('./end_replay.cjs').play(sources[i],row));
 all.forEach((row,i)=>{for(const k of ['related','foreign'])row[k].crossed=crossed[i][k]});
 console.log(JSON.stringify([summarize(all.slice(0,64),23100),summarize(all.slice(64),24100)],null,1));
}
module.exports={summarize};
