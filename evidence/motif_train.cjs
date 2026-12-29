'use strict';
const A=require('./internal_panel.cjs'),M=require('./motif.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs'),fs=require('node:fs');
function sample(h,row){
 if(h.id!==row.id)throw Error('id');
 // One independent realization per old device. Only the active path.
 const b=A.inherited(h),{p}=A.experiment(h.id);
 const k=['stable','outer','middle','deep'][Math.floor(P.rng(90277+h.id*3617)()*4)];
 const v=M.observe(b,p,row.record[k].trace);
 return {id:h.id,base:b,X:v.X,y:v.y,likelihood:v.likelihood};
}
function fit(H){
 if(H.length!==96||H.some((a,j)=>a.id!==900+j))throw Error('training');
 const I=require('./internal.cjs'),rows=H.map(h=>({...h,L:I.language(h.base.tree)}));
 const w=M.learn(rows),early=M.learn(rows.slice(0,12));
 const {curve,log}=M.discover(rows,w),first=M.discover(rows.slice(0,12),early);
 const freq={};
 for(let j=1;j<w.length;j++){
   let [x,y]=M.signature(rows[0].L[j]);freq[y]=(freq[y]||0)+w[j];
 }
 return {w,early,curve,log,first:first.curve,freq};
}
if(require.main===module){
 if(process.argv[2]==='fit')console.log(JSON.stringify(fit(A.read('motif_practice.jsonl')),null,2));
 else for(const f of process.argv.slice(2)){
   const H=A.read(f.replace('internal_','propagate_')),V=A.read(f);
   for(let j=0;j<H.length;j++)console.log(JSON.stringify(sample(H[j],V[j])));
 }
}
