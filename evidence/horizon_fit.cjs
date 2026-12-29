'use strict';
// Paired first-action objectives. One design matrix and penalty. Only
// the response column varies. A device is held constant within each fork.
const A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),P=require('./prior.cjs');
function fit(records){
 const p=16,training=[];
 for(const r of records)for(let z=0;z<2;z++){
   const X=r.rows.map(q=>q.features),Y=r.rows.map(q=>q.results[z].slice(1).map(x=>-Math.log(.004+x)));
   const mean=M=>M[0].map((_,i)=>P.avg(M.map(x=>x[i])));
   const u=mean(X),v=mean(Y);
   for(let k=0;k<X.length;k++)training.push([X[k].map((x,i)=>x-u[i]),Y[k].map((x,i)=>x-v[i])]);
 }
 const n=training.length;
 const scale=ar(p,i=>Math.max(.01,Math.sqrt(P.avg(training.map(([x])=>x[i]**2)))));
 const mat=ar(p,i=>ar(p+3,j=>i===j?.03*n:0));
 for(const [x,y] of training){
   const v=x.map((a,i)=>a/scale[i]).concat(y);
   for(let i=0;i<p;i++)for(let j=0;j<p+3;j++)mat[i][j]+=v[i]*v[j];
 }
 for(let i=0;i<p;i++){
    const d=mat[i][i];for(let j=i;j<p+3;j++)mat[i][j]/=d;
    for(let k=0;k<p;k++)if(k!==i){
       const m=mat[k][i];for(let j=i;j<p+3;j++)mat[k][j]-=m*mat[i][j];
    }
 }
 const w=t=>ar(p,i=>mat[i][p+t]/scale[i]);
 return {now:w(0),later:w(1),selective:w(2),forks:n};
}
function run(){
 const records=ar(24,i=>A.read('horizon_train_'+i+'.jsonl')).flat();
 if(records.some((r,i)=>r.id!==9100+i)||records.length!==96)throw Error('training ids');
 return {full:fit(records),early:fit(records.slice(0,24)),ms:records.reduce((s,r)=>s+r.ms,0)};
}
if(require.main===module)console.log(JSON.stringify(run(),null,1));
module.exports={fit,run};
