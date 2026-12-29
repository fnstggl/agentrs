'use strict';
// Within each identical experimental state, predict the cost difference
// between choices. No cross-task leakage of offsets or target identities.
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function fit(data,field,mask='all',cut=false){
 return ar(4,t=>{
   const rows=[];
   for(const h of data)for(const r of h.rows)if(r.t===t){
     const X=r.scores.map((z,i)=>{
       const x=z.slice(1,11).map((v,j)=>mask==='blind'&&j!==9||mask==='old'&&j>=2&&j<9?0:v);
       return x.concat(-r.scores[cut?(i+1)%7:i][field]);
     });
     const m=ar(11,j=>P.avg(X.map(x=>x[j])));
     for(const x of X)rows.push(x.map((v,j)=>v-m[j]));
   }
   const s=ar(10,i=>Math.max(.01,Math.sqrt(P.avg(rows.map(z=>z[i]**2)))));
   const M=ar(10,i=>ar(11,j=>i===j?.08*rows.length:0));
   for(const z of rows){
     const x=s.map((v,j)=>z[j]/v).concat(z[10]);
     for(let i=0;i<10;i++)for(let j=0;j<11;j++)M[i][j]+=x[i]*x[j];
   }
   for(let i=0;i<10;i++){
     const d=M[i][i];for(let j=i;j<=10;j++)M[i][j]/=d;
     for(let k=0;k<10;k++)if(k!==i){
       const x=M[k][i];for(let j=i;j<=10;j++)M[k][j]-=x*M[i][j];
     }
   }
   return s.map((v,j)=>M[j][10]/v);
 });
}
function train(data){
 assert.deepEqual(data.map(v=>v.id),ar(96,i=>12100+i));
 const checks=ar(4,()=>({changed:0,now:0,final:0,states:0}));
 for(const h of data){
    assert.equal(h.rows.length,8);
    for(const {t,scores} of h.rows){
      assert.equal(new Set(scores.map(z=>z[0])).size,7);
      assert.ok(scores.every(z=>z.length===16-t&&z.every(Number.isFinite)));
      const ix=k=>scores.reduce((i,z,j)=>z[k]<scores[i][k]?j:i,0);
      const v=checks[t];v.changed+=+(ix(11)!==ix(12));v.now+=scores[ix(11)][12];v.final+=scores[ix(12)][12];v.states++;
    }
 }
 const policies={end:fit(data,12),instant:fit(data,11),blind:fit(data,12,'blind'),short:fit(data.slice(0,24),12),
   cut:fit(data,12,'all',true),legacy:fit(data,12,'old')};
 assert.deepEqual(policies.end[3],policies.instant[3]);
 for(const v of checks){v.now/=v.states;v.final/=v.states}
 return {checks,policies};
}
if(require.main===module)console.log(JSON.stringify(train(ar(24,i=>A.read('end_train_'+i+'.jsonl')).flat()),null,1));
module.exports={fit,train};
