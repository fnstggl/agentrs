'use strict';
const {study,revise,hash}=require('./study'),assert=require('node:assert/strict');
const D=require('./devices');
for(let id=401;id<=404;id++)for(let kind of ['binary','ternary','keep','relabel']){
 const p=require('./pilot'+id+kind+'.json'),f=D.fixture(id,kind);
 const rows=f.words.map(w=>[w,f.answer(w)]);
 let turn=0;
 const a=study(p.bank,rows.slice(0,8),f.words.slice(8,16),(w,msg)=>{
  assert.equal(p.active.commits[turn++],hash(JSON.parse(msg)));
  return f.answer(w);
 });
 for(let field of ['raw','log','planner','bill'])assert.deepEqual(a[field],p.active[field]);
 assert.deepEqual(revise(a,rows.slice(16)),p.active.more);
 console.log(id,kind,turn,'matched');
}
