'use strict';
// Test whether responses selected very close to a branch boundary poison
// the readout if every point is forced onto its estimated side.
function solve(A){
  const n=A.length;
  for(let j=0;j<n;j++){
    const d=A[j][j];
    if(!(d>0))throw Error('singular');
    for(let k=j;k<=n;k++)A[j][k]/=d;
    for(let i=0;i<n;i++)if(i!==j){
      const t=A[i][j];
      for(let k=j;k<=n;k++)A[i][k]-=t*A[j][k];
    }
  }
  return A.map(v=>v[n]);
}
const M=require('./moment.cjs');
function refine(p,rows,base=p){
  if(!p.split)return p;
  const [u,v,h]=p.split;
  const d=p.left.findLastIndex(x=>x!==0)+1;
  const data=rows.map(([a,b,y])=>({x:[1,a,b,a*b,a*a,b*b,a*a*b,a*b*b,a**3,b**3].slice(0,d),z:(u*a+v*b-h-M.phi(v*a-u*b).reduce((s,x,i)=>s+x*p.m[i],0))/.021,y}));
  let c=[base.left,base.right];
  for(let step=0;step<6;step++){
    const matrices=[0,1].map(()=>Array.from({length:d},(_,i)=>Array.from({length:d+1},(_,j)=>i===j ? .003 : 0)));
    for(const {x,z,y} of data){
      const e=c.map(w=>y-x.reduce((s,a,i)=>s+a*w[i],0));
      const scale=[.09,.06,.04,.035,.035,.035][step];
      const right=1/(1+Math.exp(-z+(e[1]**2-e[0]**2)/(2*scale**2)));
      for(let b=0;b<2;b++){
        const wt=b?right:1-right;
        for(let j=0;j<d;j++)for(let k=0;k<=d;k++)matrices[b][j][k]+=wt*x[j]*(k===d?y:x[k]);
      }
    }
    c=matrices.map(a=>solve(a).concat(Array(10-d).fill(0)));
  }
  return {...p,left:c[0],right:c[1]};
}
module.exports={refine};
