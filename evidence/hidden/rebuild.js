'use strict';
const fs=require('node:fs'),D=require('./devices'),S=require('./solver'),R=require('./refine');
const {run}=require('../latent_lab/grow');
for(const line of fs.readFileSync('passive.jsonl','utf8').trim().split('\n')){
 const {id,kind,n,bank}=JSON.parse(line);
 const f=D.fixture(id,kind),rows=f.words.slice(0,n).map(w=>[w,f.answer(w)]);
 const t=process.cpuUsage(),p=new R.Refine(bank),{fits,levels}=p.add(rows);
 const cost=process.cpuUsage(t);
 for(let a of fits){
  const g=S.machine(a);
  if(rows.some(([w,y])=>run(g,w).bits!==y))throw Error('inconsistent');
 }
 console.log(JSON.stringify({id,kind,n,bank,levels,cost,raw:fits.length?S.compile(fits[0]):null}));
}
