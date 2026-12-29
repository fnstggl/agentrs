"use strict";
const P=require('./prior.cjs'),C=require('./carry.cjs'),R=require('./revision.cjs');
const assert=require('node:assert/strict'),fs=require('node:fs');
const sum=x=>x.reduce((a,b)=>a+b,0);
const same=(x,y)=>assert(Math.abs(x-y)<1e-10);
const {ms,...a}=JSON.parse(fs.readFileSync(__dirname+'/carry_0.jsonl','utf8').split('\n')[0]);
const {ms:t,...b}=C.panel(a.i);
assert.deepEqual(a,b);
const h=R.histories(90111),D=P.language(h.ops,4),L=P.language(h.ops,3),bank=C.family(D,27);
const tasks=Array.from({length:4},(_,i)=>C.host(8171+i,L,h.env.law,'bend',.37));
const unused=()=>{throw Error('access to judge')};
const limited=tasks.map(({X,y})=>({X,y,get query(){return unused()},get truth(){return unused()}}));
const z=C.train(L,bank,limited);
assert.deepEqual(z,C.train(L,bank,tasks));
assert.deepEqual(z.same,C.train(L,bank,tasks.map(()=>tasks[0])).p);
const c=C.cell(z.p);
assert.deepEqual(c.slice(0,1296),z.p.slice(0,1296));
for(let j=1296;j<c.length;j+=16)same(sum(c.slice(j,j+16)),sum(z.p.slice(j,j+16)));
for(const p of [c,z.p,C.coarse(z.p)]){
  same(sum(p),1);same(sum(p.slice(1296)),sum(z.p.slice(1296)));
}
const example=C.host(1835,D,h.env.law,'straight',0);
const base=C.evaluate(D,bank,example,12,{live:z.p});
const changed={...example,y:example.y.map((v,j)=>j>=12?v+100:v)};
assert.deepEqual(base,C.evaluate(D,bank,changed,12,{live:z.p}));
const transformed=C.evaluate(D,bank,{...example,truth:example.truth.map(x=>x+100)},12,{live:z.p});
assert.notEqual(base.live[0],transformed.live[0]);
assert.deepEqual(base.live.slice(1),transformed.live.slice(1));
console.log('fresh panel replay, label isolation, replay equality, conservation, future masking and judge separation passed');

const splitRecords=Array.from({length:24},(_,j)=>({i:j+93500,splits:R.histories(93500+j).ops.map(z=>Boolean(z.split))}));
assert.deepEqual(splitRecords,require('./carry_splits.json'));
console.log('all component fits checked');
