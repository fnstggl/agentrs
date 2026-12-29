const {world,pair,judge}=require('./tied.cjs');
// Experimental branch of the graph learner. No access to Python or hidden state.
// This module is also usable as CommonJS in Node. The public input is eight
// (input, response) pairs and 48 possible actions. buy(i) is the only query.
"use strict";
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const sum=a=>a.reduce((v,x)=>v+x,0),mean=a=>sum(a)/a.length;
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const argmax=x=>x.reduce((m,v,i)=>v>x[m]?i:m,0);
function check(ok,tag){if(!ok)throw Error(tag)}
function rnd(seed){
  let x=seed>>>0;
  return ()=>{
    x=(x+0x6d2b79f5)>>>0;
    let v=Math.imul(x^(x>>>15),1|x);
    v^=v+Math.imul(v^(v>>>7),61|v);
    return ((v^(v>>>14))>>>0)/4294967296;
  };
}
const normal=r=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
function shuffled(n,r){
  const a=seq(n);
  for(let i=n-1;i>0;i--){let j=Math.floor(r()*(i+1)); [a[i],a[j]]=[a[j],a[i]];}
  return a;
}
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function audit(data,shift) {
 const rows=[];
 for(let i=0;i<data.length;i++) {
   const env=world(i);
   for(const q of data[i]){
     const {X,Y,cols,shifted,offers}=pair(i,q.j,env.law,shift);
     const r=rnd(q.seed),[a,b,c,d,e]=shuffled(5,r),role=q.j%2;
     const tree=[role,[1-role,cols[q.k],b],[1-role,c,d]];
     const cost=(t,ops)=>judge({tree:t,ops},X,Y[q.k],q.ids)[0];
     check(Math.abs(cost(q.final,env.ops)-q.loss.live[0])<1e-9,'score');
     check(q.trail.every((s,h)=>s.q===q.ids[h]&&s.reply===Y[q.k][8+s.q]),'reply');
     check(equal(q.ids,Array.from(new Set(q.ids))),'duplicate');
     rows.push([q.loss.live[0],cost(tree,env.ops),cost(q.final,shifted),cost(tree,shifted),
                Number(equal(q.final,tree)),Number(equal(q.initial,tree)),Number(offers.includes(q.design[0]))]);
   }
 }
 const avg=b=>b[0].map((_,i)=>mean(b.map(x=>x[i])));
 return {mean:avg(rows),history:data.map((b,i)=>avg(rows.slice(i*8,i*8+8)))};
}

for(const name of ['tied','shifted']){
 const d=seq(4,j=>require('node:fs').readFileSync(__dirname+'/'+name+j+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
 console.log(name,JSON.stringify(audit(d,name==='shifted')));
}
