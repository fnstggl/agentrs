'use strict';
const {Search,bestOne}=require('./search'),P=require('./product');
const {Frontier}=require('../latent_lab/frontier');
const {run,program}=require('../latent_lab/grow'),{design}=require('../latent_lab/compete');
const crypto=require('crypto');
const hash=x=>crypto.createHash('sha256').update(JSON.stringify(x)).digest('hex');
const cpu=()=>{const t=process.cpuUsage();return t.user+t.system};
function compress(lib){
 // Only input permutations of the inferred quotient. Do not consult
 // the true generating function, its binding, arity, score or history id.
 return lib.length<=2?lib:[];
}
function induce(bank,rows){
 const q=cpu(),s=new Search(compress(bank));s.add(rows);
 const choice=s.models(1)[0],raw=choice?P.compile(choice):null;
 return {raw,work:s.work,size:s.space.size,count:s.space.choices.length,full:s.space.full,us:cpu()-q};
}
function baseline(rows){
 const q=cpu(),f=new Frontier(6,27);
 f.add(rows);
 const status=f.advance(80000,1),model=f.programs(1)[0];
 return {raw:model?program(model):null,work:f.work,status,us:cpu()-q};
}
function active(bank,initial,ask,banned){
 const s=new Search(compress(bank)),log=[],bill={steps:0,discarded:0};
 const avoid=new Set([...banned,...initial.map(t=>t[0])]);
 s.add(initial);
 const eight=s.models(1)[0];
 const at8=eight?P.compile(eight):null;
 for(let i=0;i<8;i++){
  const models=s.models(16),pop=P.hypotheses(models);
  const plan=pop.length?design(pop,s.rows,avoid,{forced:false},bill):null;
  const w=plan?plan.w:banned[i];
  const prior=pop.map(g=>run(g,w).bits);
  const event={w,prior,commit:hash(pop),plan,count:s.space.choices.length,full:s.space.full};
  const y=ask(w,JSON.stringify(event));
  avoid.add(w);log.push({...event,y});
  s.add([[w,y]]);
 }
 const model=s.models(1)[0];
 const raw=model?P.compile(model):null;
 return {log,bill,work:s.work,raw,model,at8,size:s.space.size,count:s.space.choices.length,full:s.space.full};
}
function compare(bank,wrong,initial,ask,reserved,passive,late){
 const begin=cpu();
 const live=active(bank,initial,ask,reserved);
 const liveUS=cpu()-begin;
 const current=initial.concat(live.log.map(z=>[z.w,z.y]));
 const raw={live:live.raw,eight:live.at8};
 const diagnostics={};
 function add(name,record){
  const {raw:g,...cost}=record;raw[name]=g;diagnostics[name]=cost;
 }
 if(live.model){
  raw.cut=P.compile(live.model,'cut');
  raw.sham=P.compile(live.model,'sham');
  raw.restore=P.compile(JSON.parse(JSON.stringify(live.model)));
  if(raw.restore!==raw.live)throw Error('restore');
 }
 add('cold',induce(bank,current));add('reverse',induce(bank,current.slice().reverse()));
 const tape=passive();
 add('passive',induce(bank,initial.concat(tape)));
 add('flat',baseline(current));
 const wrongFit=induce(wrong,current);
 add('wrongOnly',wrongFit);
 raw.guardedWrong=wrongFit.raw||raw.flat;
 const s=new Search(compress(bank));s.add(current);
 const base=bestOne(s.lib,s.data,s.work);
 raw.single=base?P.compile(base):null;
 diagnostics.single=s.work;
 // Only after saving every earlier graph request the remaining labels.
 const extra=late();
 add('all',induce(bank,current.concat(extra)));
 const {model,...details}=live;
 return {raw,live:{...details,us:liveUS,missing:model?.missing.length??null},diagnostics,
         data:current.concat(extra),passive:tape.slice(0,8)};
}
module.exports={induce,active,compare,hash,cpu};
