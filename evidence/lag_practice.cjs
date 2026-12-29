'use strict';
// Counterfactual practice. Every explored reply is charged. No access to a
// mechanism ID, correct lag, or latent value is needed to train the policy.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),I=require('./inverse.cjs');
function study(i){
  const start=Date.now(),{public:p,ops,twins,componentFits}=T.host(i,2);
  const read=T.compile(ops,p,2),X=p.X.concat(p.offers),r=P.rng(9981+31*i);
  const w=twins[0],rows=[];
  const sample=({choices,ids,y})=>{
    const batch=choices.map(c=>[r(),c]).sort((a,b)=>a[0]-b[0]).slice(0,6);
    rows.push(batch.map(([,c])=>{
      const x=ids.concat(8+c.id),z=y.concat(w.replies[c.id]);
      const a=read(x,z).programs;
      return [c.features,I.score(a,x.map(j=>X[j]),z,w),c.id];
    }));
  };
  const mode=['variance','info','random','similar'][i%4];
  const {trace}=T.play(p,read,j=>w.replies[j],mode,null,sample);
  return {i,componentFits,rows,path:trace.map(a=>a[0]),ms:Date.now()-start};
}
function fit(records){
  // Regress on differences within the same decision. Clipping the target
  // prevents a catastrophic rollout from deciding the entire experiment.
  const n=7,A=T.ar(n,i=>T.ar(n+1,j=>i===j?1:0));
  for(const h of records)for(const set of h.rows)for(let i=0;i<set.length;i++)for(let j=0;j<i;j++){
    const d=set[i][0].map((v,k)=>v-set[j][0][k]);
    d.push(Math.tanh(Math.log((set[j][1]+.001)/(set[i][1]+.001))));
    for(let u=0;u<n;u++)for(let v=0;v<=n;v++)A[u][v]+=d[u]*d[v];
  }
  for(let i=0;i<n;i++){
    const scale=A[i][i];
    for(let j=i;j<=n;j++)A[i][j]/=scale;
    for(let k=0;k<n;k++)if(i!==k){
      const b=A[k][i];for(let j=i;j<=n;j++)A[k][j]-=b*A[i][j];
    }
  }
  return A.map(a=>a[n]);
}
module.exports={fit,study};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(study(+i)));
