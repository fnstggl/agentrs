'use strict';
const R=require('./transit_read.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs');
const {avg}=P;
function analyze(H){
 const gap=R.compare(H.length,875201);
 function one(k){
  const arms={},rec={},contrast={};
  for(const name of Object.keys(H[0][k].arms)){
    const z=H.map(h=>h[k].arms[name]);
    const vals={component:z.map(a=>a.component),early:z.map(a=>avg(a.loss.slice(0,3))),
      final:z.map(a=>a.loss[4]),cold:z.map(a=>a.refits[4]),curve:z.map(a=>avg(a.loss))};
    arms[name]=vals;
    rec[name]={...Object.fromEntries(Object.entries(vals).map(([a,x])=>[a,avg(x)])),
      reached:z.filter(v=>v.loss[4]<=.01).length,ms:z.reduce((s,a)=>s+a.ms,0)};
  }
  for(const n of [5,8]){
    const a='adapt'+n;
    const pair=(b,c)=>Object.fromEntries(Object.keys(arms[b]).map(v=>[v,gap(arms[b][v],arms[c][v])]));
    const tests=Object.fromEntries(['scale'+n,'ridge'+n,'rigid'+n,'fixed'+n,'full'].map(b=>[b,pair(b,a)]));
    const same=pair('scale'+n,'same'+n),equal=['scale'+n,'ridge'+n].every(b=>tests[b].curve.positive);
    const noninferior=['curve','final','cold'].every(v=>tests.full[v].lo>-.01);
    const repair=tests['rigid'+n].curve.positive&&tests['rigid'+n].component.positive;
    const fallback=H.map(h=>h[k].probes.adapt[n-1][3]);
    contrast[n]={tests,same,equal,noninferior,repair,abandon:fallback.filter(x=>x>.5).length,prob:avg(fallback)};
  }
  return {rec,contrast};
 }
 const linked=one('linked'),shifted=one('shifted'),l=linked.contrast[5],s=shifted.contrast[8];
 return {linked,shifted,shared:l.equal&&l.same.curve.positive,repair:s.repair&&s.tests.scale8.curve.lo>-.01,
  savings:l.noninferior&&s.noninferior,designed:l.tests.fixed5.curve.positive,
  times:T.ar(3,j=>H.reduce((t,a)=>t+a.times[j],0)),signs:H.filter(h=>h.sign.slice().sort().join()==='1,2').length};
}
module.exports={analyze};
if(require.main===module)console.log(JSON.stringify(analyze(R.read('probe',700)),null,2));
