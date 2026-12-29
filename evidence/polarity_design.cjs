'use strict';
// Generate steady interventions. Make clock and unknown control irrelevant,
// then test where the two retained sensor computations diverge.
const G=require('./polarity_graph.cjs'),U=require('./polarity_trust.cjs'),
 E=require('./motif_engine.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function plan(s,seed){
 const random=P.rng(seed),draw=()=>{const x=ar(4,()=>2*random()-1);return x.concat(x,x,0,0)};
 const estimate=op=>{
   const g={tree:s.tree,ops:[s.smooth,op],site:0,rule:[]};
   const f=x=>G.run(g,x,0),{a,b}=E.affine(s.p.X.map(f),s.p.y);
   return x=>a*f(x)+b;
 };
 const a=estimate(s.models.original),b=estimate(s.models.full);
 const score=x=>({x,old:a(x),revised:b(x),gap:Math.abs(a(x)-b(x))});
 const blind=score(draw());let test=blind;
 for(let i=1;i<2048;i++){
   const v=score(draw());
   if(v.gap>test.gap)test=v;
 }
 return {blind,test};
}
function solve(s,rule,probe,buy,measure,forced,mode){
 // Collect seven common responses before the new intervention. The order
 // is chosen on ordinary offers, independently of the synthetic reply.
 const p={...s.p,offers:s.p.offers.slice()},j=forced[7];
 p.offers[j]=probe.x;
 const full=G.compile({...s,p},rule);
 const old=G.compile({...s,p,models:{full:s.models.original}},rule);
 const m=mode==='either'?full.concat(old):full;
 let paid=0;
 const q=G.investigate(m,p,i=>{
    if(++paid>8)throw Error('budget');
    return i===j?measure(probe.x):buy(i);
 },forced);
 const v=q.trace.at(-1)[5];
 const oldWins=Math.abs(v-probe.old)<Math.abs(v-probe.revised);
 const chosen=mode==='direct'&&oldWins?old:m;
 const u=U.decide(chosen,q.trace,p);
 return {graph:u.chosen,oldWins,observed:v,p,at:q.at,paid};
}
module.exports={plan,solve};
