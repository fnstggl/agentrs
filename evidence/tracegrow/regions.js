'use strict'
const {sum,range,setup,shuffle,random,argmax,dist}=require('./editor')
const {problem}=require('./practice')
const {fit,predict}=require('./value')
// General integer squared-error metric. The coarse version fits in D01.
function error(x,y){
  let a=0
  for(let i=0;i<x.length;i++)a+=Math.round((x[i]-y[i])**2/20)
  return a
}
function prep(X){
  const P=setup(X)
  P.E=X.map(x=>X.map(z=>error(x,z)))
  P.near=P.D.map(d=>P.I.slice().sort((a,b)=>d[a]-d[b]))
  return P
}
function offers(P,paid){
  const {X,D,I,h,near}=P
  const id=paid.map(a=>a[0]).sort((a,b)=>a-b),choices=[]
  const s={}
  for(const [i,y] of paid)s[i]=y
  for(const i of I){
    if(i in s)continue
    const order=id.slice().sort((a,b)=>D[i][a]-D[i][b])
    const [a,b]=order
    for(const j of [a,b]){
      const v=s[j],u=order.find(k=>s[k]!==v)
      const other=u===undefined?10:D[i][u]/h
      const p=near[i].slice(1,7)
      const q=near[j].slice(1,7)
      const weight=z=>Math.exp(-D[i][z]/h)
      const total=sum(id.map(weight))
      const agree=sum(id.map(k=>+(s[k]===v)*weight(k)))/(total+.0001)
      const geom=D[i][j]/h
      const f=[geom,D[i][a]/h,D[i][b]/h,other,other-geom,geom/(.01+other),
        D[i][p[3]]/h,D[j][q[3]]/h,sum(p.map(z=>+q.includes(z)))/6,
        near[i].indexOf(j)/I.length,near[j].indexOf(i)/I.length,
        +(j===a),+(s[a]===s[b]),agree,total,paid.length/16,
        sum(id.map(k=>+(s[k]===v)))/paid.length,
        sum(p.map(z=>+(z in s&&s[z]===v)))/6,
        sum(p.map(z=>+(z in s&&s[z]!==v)))/6]
      choices.push({i,j,f,score:(D[i][b]-D[i][j])/(D[i][b]+1)})
    }
  }
  return choices
}
function lock(paid,edges){
  const ids=paid.map(v=>v[0]).sort((a,b)=>a-b)
  return ids.map(i=>[i,i]).concat(edges.map(a=>[a.i,a.j]))
}
function route(branch,d){
  let i=0
  for(let j=1;j<branch.length;j++)if(d[branch[j][0]]<d[branch[i][0]])i=j
  return branch[i][1]
}
function refit(P,branch,paid){
  const counts={}
  for(const [i,y] of paid){
    const k=route(branch,P.E[i]);counts[k]=(counts[k]||0)+2*y-1
  }
  return d=>+((counts[route(branch,d)]||0)>0)
}
function design(data,seed){
  const r=random(seed+2111)
  const {X,labels,Z,q}=problem(data,seed,'train',r(2))
  // Match the number of available unlabelled rows by thinning uniformly.
  const pos=range(8).concat(shuffle(range(X.length).slice(8),r).slice(0,27))
  const P=prep(pos.map(i=>X[i]))
  const n=[8,12,16][r(3)]
  const tape=pos.slice(0,n+4).map((i,j)=>[j,labels[i]])
  const paid=tape.slice(0,n),o=offers(P,paid)
  const test=Z.slice(0).map(x=>P.X.map(z=>error(x,z)))
  const utility=edges=>{
    const read=refit(P,lock(paid,edges),tape)
    return sum(test.map((d,i)=>+(read(d)===q[i])))
  }
  const base=utility([])
  return {seed,n,base,trials:q.length,rows:o.map(a=>[a.f,a.score,utility([a])-base])}
}
function trainEdges(data){
  const ds=range(256).map(j=>design(data,92200+j))
  return {v:fit(ds),effects:ds.map(d=>[d.seed,d.n,d.base,d.rows.map(a=>a[2])])}
}
// Protect up to half the slots across payments. A new direct observation
// always supersedes a borrowed connection.
function revise(P,paid,v,prev,rule){
  const o=offers(P,paid)
  const chosen=[]
  const scores=o.map(a=>rule==='learn'?predict(a.f,v):a.score)
  const update=(i)=>{
    const a=o[i]
    if(scores[i]>0&&!chosen.some(b=>b.i===a.i))chosen.push({i:a.i,j:a.j,value:scores[i]})
  }
  for(const old of prev){
    if(chosen.length>=3)break
    const k=o.findIndex(a=>a.i===old.i&&a.j===old.j)
    if(k>=0)update(k)
  }
  for(const i of range(o.length).sort((i,j)=>scores[j]-scores[i])){
    if(chosen.length>=6)break
    update(i)
  }
  return {edges:chosen,attempted:o.length}
}
module.exports={error,prep,offers,lock,route,refit,design,trainEdges,revise}
