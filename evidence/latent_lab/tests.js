'use strict';
const L=require('./latent'),V=require('./vm'),T=require('./trial'),H=require('./host');
function check(b){if(!b)throw Error('regression')}
function tests(){
 const r=H.random(9);
 for(let i=0;i<16;i++){
  const m={bases:Array.from({length:42},()=>r(2)),edits:Array.from({length:i},(_,j)=>[j,r(8192)])};
  const fn=V.runner(V.compile(m));
  for(let j=0;j<32;j++){
   const w=H.stream(r,24);
   check(fn(w)===L.predict(m,w));
  }
 }
 const weights=Array(L.groups.length).fill(1);
 const a=L.init(weights);
 L.add(a,[['011','000'],['211','001']]);
 let g=L.build(a);
 check(g.edits.length===1&&g.edits[0][0]===7);
 check(L.predict(g,'011')==='000'&&L.predict(g,'211')==='001');
 const reverse=T.fit(a.rows.slice().reverse(),weights)[0];
 check(JSON.stringify(g)===JSON.stringify(reverse));
 const b=L.init(weights);
 L.add(b,[['011','000']]);
 const old=L.build(b);
 const event=L.choose(b,old,'live',new Set());
 check(event.oldConsistent&&event.alternatives.length>0);
 for(let t of event.alternatives){
  const rival={...old,edits:[[t.k,t.v]]};
  check(L.predict(rival,'011')==='000'&&t.pred===L.predict(rival,event.w)&&t.pred[t.t]!==event.before[t.t]);
 }
 return {vmEquivalences:512,syntheticSplit:g.edits[0],rivals:event.alternatives.length};
}
module.exports={tests};
