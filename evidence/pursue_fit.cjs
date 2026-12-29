'use strict';
const fs=require('node:fs'),P=require('./prior.cjs'),T=require('./temporal.cjs');
const price=.01;
function decide(node,x){
 while(typeof node!=='boolean')node=x[node.feature]<=node.cut?node.low:node.high;
 return node;
}
// Backward induction. At every purchase learn a small decision tree
// minimizing regret on real continuations, with a per-split charge.
function fit(A,depth=2,only=null){
 const choices=T.ar(4),value=A.map(v=>v.scores[4]);
 let tried=0;
 for(let t=3;t>=0;t--){
   const rows=A.map((v,i)=>({x:v.states[t],now:v.scores[t],later:price+value[i]}));
   function node(R,d){
     const now=R.reduce((s,v)=>s+v.now,0),later=R.reduce((s,v)=>s+v.later,0);
     let best={rule:now<=later,loss:Math.min(now,later)};
     if(!d||R.length<20)return best;
     for(const j of (only===null?T.ar(9,i=>i+1):[only])){
       const seq=R.map(q=>q.x[j]).sort((a,b)=>a-b);
       for(let i=1;i<=9;i++){
         const cut=seq[Math.floor(seq.length*i/10)];
         const left=[],right=[];
         for(const row of R)(row.x[j]<=cut?left:right).push(row);
         if(Math.min(left.length,right.length)<10)continue;
         const l=node(left,d-1),r=node(right,d-1),loss=l.loss+r.loss+.035;
         tried++;
         if(loss<best.loss)best={rule:{feature:j,cut,low:l.rule,high:r.rule},loss};
       }
     }
     return best;
   }
   choices[t]=node(rows,depth).rule;
   rows.forEach((r,i)=>value[i]=decide(choices[t],r.x)?r.now:r.later);
 }
 return {choices,tried,training:P.avg(value)};
}
function build(a){
 if(a.length!==96||a.some((v,i)=>v.id!==i+100))throw Error('archive');
 const rows=a.flatMap(q=>[q.out.linked,q.out.independent]);
 const shuffled=rows.map((v,i)=>({...v,scores:rows[(i+47)%rows.length].scores}));
 const models={tree:fit(rows),small:fit(rows.slice(0,48)),shuffled:fit(shuffled),info:fit(rows,1,2),fixed:fit(rows,0)};
 return {price,models,means:T.ar(5,i=>P.avg(rows.map(q=>q.scores[i])))};
}
module.exports={price,build,fit,decide};
if(require.main===module)console.log(JSON.stringify(build(fs.readFileSync(__dirname+'/pursue_practice.jsonl','utf8').trim().split('\n').map(JSON.parse)),null,2));
