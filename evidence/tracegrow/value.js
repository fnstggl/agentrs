'use strict'
const {sum,range,random,dot,argmax}=require('./editor')
function norm(x,v){return x.map((u,i)=>(u-v.mean[i])/v.sd[i])}
function forward(x,v){
  const h=v.w.map(t=>Math.tanh(dot(t,x)))
  return [dot(h,v.u)+v.c,h]
}
function predict(f,v){return forward(norm(f,v).concat(1),v)[0]}
function fit(ds){
  const raw=ds.flatMap(d=>d.rows.map(a=>[a[0],a[2]/d.trials]))
  const r=random(97742),dim=raw[0][0].length,H=24
  const mean=range(dim).map(i=>sum(raw.map(a=>a[0][i]))/raw.length)
  const sd=range(dim).map(i=>Math.max(.01,Math.sqrt(sum(raw.map(a=>(a[0][i]-mean[i])**2))/raw.length)))
  const w=range(H).map(()=>range(dim+1).map(()=>(r()-.5)*.58))
  const v={mean,sd,w,u:range(H).map(()=>(r()-.5)*.02),c:0}
  const pairs=raw.map(([a,b])=>[norm(a,v).concat(1),b])
  const weights=w.concat([v.u,[0]])
  const zero=()=>weights.map(a=>a.map(()=>0))
  const d=zero(),m=zero(),s=zero(),batch=96
  for(let t=1;t<=1100;t++){
    for(let i=0;i<batch;i++){
      const [x,y]=pairs[r(pairs.length)],[p,h]=forward(x,v)
      const e=(p-y)/batch
      for(let j=0;j<H;j++){
        const g=e*v.u[j]*(1-h[j]*h[j])
        for(let l=0;l<=dim;l++)d[j][l]+=g*x[l]
        d[H][j]+=e*h[j]
      }
      d[H+1][0]+=e
    }
    const lr=.002*Math.sqrt(1-.999**t)/(1-.9**t)
    for(let j=0;j<weights.length;j++)for(let k=0;k<weights[j].length;k++){
      const g=d[j][k]
      m[j][k]=.9*m[j][k]+.1*g
      s[j][k]=.999*s[j][k]+.001*g*g
      weights[j][k]-=lr*m[j][k]/(Math.sqrt(s[j][k])+1e-8)
      d[j][k]=0
    }
    v.c=weights[H+1][0]
  }
  return v
}
function evaluate(ds,v){
  const effects=ds.flatMap(d=>d.rows.map(a=>a[2]))
  const groups=ds.map(d=>{
    if(!d.rows.length)return [0,0,0,0,0]
    const p=d.rows.map(a=>predict(a[0],v)),g=d.rows.map(a=>a[2]/d.trials)
    return [Math.max(...p)>0?g[argmax(p)]:0,g[argmax(p)],g[argmax(d.rows.map(a=>a[1]))],sum(g)/g.length,Math.max(0,...g)]
  })
  const avg=range(5).map(i=>sum(groups.map(a=>a[i]))/groups.length)
  const work=Object.fromEntries(Object.keys(ds[0].cost).map(k=>[k,sum(ds.map(d=>d.cost[k]))]))
  return {episodes:ds.length,edits:effects.length,help:effects.filter(e=>e>0).length,hurt:effects.filter(e=>e<0).length,
      avg,work,groups}
}
module.exports={predict,fit,evaluate}
