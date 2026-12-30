'use strict';
const {Editor,run,blank,compile}=require('./editor');
const {meter,propose,Reopen}=require('./fork');
const {practice,fit}=require('./priority');
const {training}=require('./numeric');
const learned=require('./priority.json');
const assert=require('node:assert/strict');
const {refit}=require('./preflight');
const t=fit();
assert.deepEqual(t.bills,learned.bills);
assert(t.w.every((w,i)=>Math.abs(w-learned.w[i])<1e-12));
let n=0,arms=0;
for(let i=0;i<96;i++){
 const init=training(i).slice(0,8),m=new Editor(blank());
 m.add(init);m.advance(1200,1);
 const a=m.view()[0];if(!a)continue;
 const opts=propose(a.g,init,meter());
 for(let {alt,prefix} of opts){
  n++;
  assert.equal(alt.size,a.g.size+1);
  for(let [w,y] of init)assert.equal(run(alt,w),y);
  assert.notEqual(run(alt,prefix).at(-1),run(a.g,prefix).at(-1));
 }
 if(!opts.length)continue;
 for(let q=0;q<2;q++){
  const e=new Reopen(blank(),init,[],learned.w);
  const u=e.propose(1200),p=JSON.parse(u.commit);
  assert.throws(()=>e.export(50),/unpaid/);
  const graph=q?e.pending.alt:e.pending.g;
  assert.equal(e.observe(p.predictions[q]),q);
  const {raw}=e.export(1200);
  assert.equal(raw,compile(graph));
  const y=refit(raw,e.m.rows).answer(p.w);
  assert.equal(y,p.predictions[q]);arms++;
 }
}
console.log(JSON.stringify({candidates:n,arms}));
