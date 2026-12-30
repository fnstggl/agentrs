'use strict'
const range = n=>Array.from({length:n},(_,i)=>i)
const sum = a=>a.reduce((s,b)=>s+b,0)
const argmax = a=>a.reduce((i,x,j)=>x>a[i]?j:i,0)
function random(seed) {
  let x=seed>>>0
  return function(n=0){
    x=(x+0x6d2b79f5)>>>0
    let y=x
    y=Math.imul(y^(y>>>15),y|1)
    y^=y+Math.imul(y^(y>>>7),y|61)
    const u=((y^(y>>>14))>>>0)/4294967296
    return n?Math.floor(n*u):u
  }
}
function shuffle(a,r){
  a=a.slice()
  for(let i=a.length-1;i>0;i--){const j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}
  return a
}
function dot(x,y){let a=0;for(let i=0;i<x.length;i++)a+=x[i]*y[i];return a}
function dist(x,y){let a=0;for(let i=0;i<x.length;i++)a+=(x[i]-y[i])**2;return a}
function mean(X,ids){
  const v=Array(X[0].length).fill(0)
  for(const i of ids)for(let j=0;j<v.length;j++)v[j]+=X[i][j]
  return v.map(z=>z/ids.length)
}
function setup(X){
  const I=range(X.length), D=X.map(x=>X.map(y=>dist(x,y)))
  const nn=D.map((d,i)=>I.filter(j=>j!==i).sort((a,b)=>d[a]-d[b]).slice(0,8))
  const h=Math.max(1,sum(nn.map((r,i)=>D[i][r[3]]))/X.length)
  const el=[]
  nn.forEach((r,i)=>r.forEach(j=>el.push([i,j,Math.exp(-D[i][j]/h)])))
  return {X,D,nn,h,el,I,cost:{proposed:0,distinct:0,groups:0,expanded:0}}
}
function leaf(t,x){
  let k=''
  while(t[k]){const [w,b]=t[k];k+=dot(x,w)>b?'1':'0'}
  return k
}
function split(a,b){
  const v=b.map((x,i)=>x-a[i]),s=Math.max(1,...v.map(Math.abs))
  const w=v.map(x=>Math.round(3*x/s))
  return [w,Math.floor((dot(a,w)+dot(b,w))/2)]
}
function head(t,X,paid){
  const counts={}
  for(const [i,y] of paid){
    const k=leaf(t,X[i]);counts[k]=(counts[k]||0)+2*y-1
  }
  return x=>Number((counts[leaf(t,x)]||0)>0)
}
function candidates(P,t,paid,r,m=10) {
  const {X,D,I,el,cost}=P
  const keys=X.map(x=>leaf(t,x)),cand=[]
  cost.expanded++
  for(const k of new Set(keys)){
    const ids=I.filter(i=>keys[i]===k),n=ids.length
    if(n<9)continue
    const here=paid.filter(([i])=>keys[i]===k),N=here.length
    const pos=here.filter(a=>a[1]).map(a=>a[0]),neg=here.filter(a=>!a[1]).map(a=>a[0])
    const edges=el.filter(([i,j])=>keys[i]===k&&keys[j]===k)
    const center=mean(X,ids), variance=1+sum(ids.map(i=>dist(X[i],center)))/n
    const seen=new Set()
    cost.groups++
    for(let u=0;u<m;u++){
      const i=ids[r(n)],j=u%2?ids[r(n)]:ids[argmax(ids.map(z=>D[i][z]))]
      let a=X[i],b=X[j]
      if(pos.length&&neg.length&&u<m/3){
        a=u?X[neg[r(neg.length)]]:mean(X,neg)
        b=u?X[pos[r(pos.length)]]:mean(X,pos)
      }
      for(let l=0;l<4;l++){
        const [w,th]=split(a,b),bit=[],A=[],B=[]
        let ma=0,mi=Infinity,sq=0
        cost.proposed++
        for(const i of ids){
          const v=dot(w,X[i])-th-.5
          ma+=Math.abs(v);mi=Math.min(mi,Math.abs(v));sq+=v*v
          bit[i]=v>0?1:0
          ;(v>0?B:A).push(i)
        }
        if(!A.length||!B.length)break
        a=mean(X,A);b=mean(X,B)
        const key=ids.map(i=>bit[i]^bit[ids[0]]).join('')
        if(seen.has(key))break
        seen.add(key)
        const size=B.length
        if(Math.min(size,n-size)<3)continue
        cost.distinct++
        let cut=0,da=0,db=0
        for(const [i,j,v] of edges){
          if(bit[i]!==bit[j])cut+=v
          da+=v*(2-bit[i]-bit[j]); db+=v*(bit[i]+bit[j])
        }
        const nc=cut*(1/(da+.001)+1/(db+.001))
        const h=sum(here.map(([i])=>bit[i])),p=sum(pos.map(i=>bit[i])),q=pos.length-p
        const gain=Math.max(p,h-p)+Math.max(q,N-h-q)-Math.max(pos.length,neg.length)
        const rate=Math.abs((p+.5)/(h+1)-(q+.5)/(N-h+1))
        const sep=dist(a,b)/variance,bal=size*(n-size)/(n*n),conf=Math.min(pos.length,neg.length)
        const supervised=rate*Math.sqrt(h*(N-h))/(N+1)
        const feat=[n/X.length,N/16,conf/8,k.length/6,paid.length/16,4*bal,sep,sep*bal,nc,
          ma/Math.sqrt(1+n*sq),mi/Math.sqrt(1+sq/n),gain/(N+1),Math.min(h,N-h)/(N+1),
          rate,supervised,Number(!h||h===N),Math.abs(size/n-h/(N+.001)),gain/(1+conf),
          Math.min(size,n-size)/n]
        const score=n/X.length*(4*supervised+gain/(1+conf)+.3*bal*sep-.1*nc)
        cand.push({k,w,th,feat,score})
      }
    }
  }
  return cand
}
function edit(t,a){return {...t,[a.k]:[a.w,a.th]}}
module.exports={range,sum,argmax,random,shuffle,dot,dist,mean,setup,leaf,head,candidates,edit}
