'use strict'
const {range,argmax,sum,setup,dist}=require('./editor')
function solve(A,b){
  const M=A.map((r,i)=>r.concat(b[i]))
  for(let i=0;i<b.length;i++){
    let k=i
    for(let j=i+1;j<b.length;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j
    ;[M[k],M[i]]=[M[i],M[k]]
    const v=M[i][i]
    if(!(Math.abs(v)>1e-12))throw Error('singular')
    for(let j=i;j<=b.length;j++)M[i][j]/=v
    for(let j=0;j<b.length;j++)if(j!==i){
      const w=M[j][i]
      for(let l=i;l<=b.length;l++)M[j][l]-=M[i][l]*w
    }
  }
  return M.map(a=>a.at(-1))
}
function conventional(X,paid,Z){
  const {h,D,el}=setup(X)
  const K=d=>Math.exp(-d/(3*h))
  const A=paid.map(([i])=>paid.map(([j])=>K(D[i][j])+.05*Number(i===j)))
  const y=paid.map(a=>a[1]*2-1)
  const u=solve(A,y)
  const W=X.map(()=>X.map(()=>0))
  for(const [i,j,v] of el){W[i][j]+=v;W[j][i]+=v}
  const L=W.map((w,i)=>w.map((v,j)=>i===j?sum(w)+.005:-v))
  const b=X.map(()=>0)
  for(const [i,a] of paid){L[i][i]+=100;b[i]=100*(2*a-1)}
  const harmonic=solve(L,b)
  const out={kernel:[],propagate:[],nearest:[],vote:[]}
  for(const x of Z){
    const d=X.map(z=>dist(x,z))
    const ids=range(X.length).sort((i,j)=>d[i]-d[j]).slice(0,6)
    const nn=y[argmax(paid.map(([i])=>-d[i]))]
    const p=sum(ids.map(i=>harmonic[i]*Math.exp(-d[i]/h)))
    const q=sum(paid.map(([i],j)=>u[j]*K(d[i])))
    out.kernel.push(+(q>0));out.nearest.push(+(nn>0));out.propagate.push(+(p>0))
    out.vote.push(+((q>0)+(nn>0)+(p>0)>=2))
  }
  return out
}
module.exports={solve,conventional}
