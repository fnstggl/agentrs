'use strict';
// No access to device IDs, types, masks or recipient data. Construct a
// new program on episodes that the incumbent cannot explain. Iterate
// assignment and re-induction, accounting for per-episode sign ambiguity.
const W=require('./group_spectrum.cjs'),P=require('./prior.cjs');
function evidence(rule,rows){
 const z=rows.map(([x,y])=>W.run(rule,x)*y),m=P.avg(z);
 return z.reduce((s,v)=>s+(v-m)**2,0);
}
function grow(history){
 const pooled=W.learn(history).best;
 const ranked=history.map((q,i)=>[evidence(pooled,q),i]).sort((a,b)=>b[0]-a[0]);
 const active=ranked.slice(0,Math.floor(history.length/2)).map(q=>history[q[1]]);
 let rules=[pooled,W.learn(active).best],books=[],work=2;
 const initial=rules;let selected;
 for(let pass=0;pass<4;pass++){
   const gap=history.map((rows,i)=>[evidence(rules[0],rows)-evidence(rules[1],rows),i]).sort((a,b)=>b[0]-a[0]);
   const next=new Set(gap.slice(0,Math.floor(history.length/2)).map(q=>q[1]));
   selected=history.map((_,i)=>+next.has(i));
   books.push({sizes:rules.map(r=>r.length),loss:P.avg(history.map((rows,i)=>evidence(rules[selected[i]],rows)))});
   if(pass!==3){
      rules=[0,1].map(k=>W.learn(history.filter((_,i)=>selected[i]===k)).best);work+=2;
   }
 }
 return {pooled,rules,initial,selected,books,work};
}
module.exports={grow,evidence};
