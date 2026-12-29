'use strict';
const H=require('./curve_host.cjs'),M=require('./moment.cjs'),R=require('./revision.cjs'),P=require('./prior.cjs'),S=require('./sections.cjs'),T=require('./temporal.cjs');
function learn(i,shape){
  const h=H.teacher(i,shape).channel(1),rows=h.rows.slice(0,96),p=R.surface(rows).p;
  if(!p.split)return {i,m:null};
  const {m,C}=M.estimate(rows,p,h.budget(),M.standard());
  return {i,m,C};
}
function choices(h,prior){
  const first=h.rows.slice(0,96),p=R.surface(first).p,uniform=R.surface(h.rows).p;
  if(!p.split)return {uniform,sections:uniform,plain:uniform,trained:uniform};
  const sections=S.learn(first,p,h.budget(),false).model;
  const plain=M.estimate(first,p,h.budget(),M.standard()).model;
  const trained=M.estimate(first,p,h.budget(),prior).model;
  return {uniform,sections,plain,trained};
}
function check(i,prior){
  const r=P.rng(14700+171*i),test=T.ar(1024,()=>[2*r()-1,2*r()-1]);
  return ['linear','arc','wave'].map(shape=>{
    const h=H.teacher(i,shape).channel(1);
    return Object.values(choices(h,prior)).map(p=>P.avg(test.map(x=>(M.apply(p,...x)-h.query(x))**2)));
  });
}
module.exports={choices,check,learn};
if(require.main===module){
  if(process.argv[2]==='train'){
    const start=Date.now(),records=T.ar(64,j=>learn(102300+j,j%2?'arc':'linear'));
    console.log(JSON.stringify({records,prior:M.train(records),ms:Date.now()-start}));
  }else{
    const {prior}=require('./moment_memory.json');
    for(const i of process.argv.slice(2))console.log(JSON.stringify({i:+i,loss:check(+i,prior)}));
  }
}
