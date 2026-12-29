'use strict';
const R=require('./transit_read.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs');
const {avg}=P;
function analyze(H){
 const gap=R.compare(H.length,309745);
 function one(keys){
    const arms={},rec={},contrast={};
    for(const name of Object.keys(H[0].linked.arms)){
      const a=f=>H.map(h=>avg(keys.map(k=>f(h[k].arms[name]))));
      const d={curve:a(v=>avg(v.loss)),early:a(v=>avg(v.loss.slice(0,3))),final:a(v=>v.loss[4]),cold:a(v=>v.refits[4])};
      arms[name]=d;
      rec[name]={...Object.fromEntries(Object.entries(d).map(([a,x])=>[a,avg(x)])),
        ms:a(v=>v.ms).reduce((s,x)=>s+x,0)*keys.length,reached:avg(a(v=>+(v.loss[4]<=.01)))};
    }
    function compare(x,y){return Object.fromEntries(Object.keys(arms[x]).map(j=>[j,gap(arms[x][j],arms[y][j])]))}
    for(const k of ['point','soft','turn','eight','full'])contrast[k]=compare(k,'joint');
    contrast.fixed=compare('point','fixed');contrast.eightFull=compare('full','eight');
    contrast.scaleFull=compare('full','scale');contrast.eightScale=compare('scale','eight');
    const near=k=>['curve','final','cold'].every(j=>contrast[k][j].lo>-.01);
    return {rec,contrast,eight:near('eightFull'),scale:near('scaleFull'),joint:near('full')};
 }
 const linked=one(['linked']),shifted=one(['shifted']),overall=one(['linked','shifted']);
 const pass=['point','soft','turn','fixed'].every(k=>overall.contrast[k].curve.positive)&&
    [linked,shifted].every(q=>q.contrast.point.curve.mean>0)&&overall.contrast.point.cold.lo>-.01;
 return {linked,shifted,overall,pass,eight:linked.eight&&shifted.eight,scale:linked.scale&&shifted.scale,
    times:T.ar(3,j=>H.reduce((t,a)=>t+a.times[j],0))};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('propagate',900)),null,2));
