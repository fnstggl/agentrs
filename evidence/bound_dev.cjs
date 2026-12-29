'use strict';
const A=require('./internal_panel.cjs'),T=require('./bound_trial.cjs'),H=require('./group_host.cjs');
const sources=A.read('group_sources.jsonl');
function trial(h,row){
 const out={id:h.id};require('./hinge.cjs').install();
 for(const change of [false,true]){
   const {p,worlds,seed}=T.cases(h,row,H,change);
   let first;
   for(const k of ['conditional','fixed','greedy','total']){
     if(change&&k!=='conditional')continue;
     const arms=out[change?'open':k]=[];
     let plan=k==='fixed'?first:null;
     for(const w of worlds){
       const r=T.run(h.base,p,row.rules,w.instrument(),k,seed,plan);
       plan=r.first;if(k==='conditional')first=plan;
       arms.push(T.grade(p,w,row.rules,r));
     }
   }
 }
 out.group=['old','alternative','unrelated'].map(k=>row[k].full.slice(0,1));
 return out;
}
for(const file of process.argv.slice(2))for(const row of A.read(file))console.log(JSON.stringify(trial(sources.find(h=>h.id===row.id),row)));
