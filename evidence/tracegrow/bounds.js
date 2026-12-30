'use strict'
const {problem}=require('./practice')
const {sum,dist}=require('./editor')
const {emit}=require('./emit')
const {apply}=require('./check')
const {lock}=require('./regions')
// Pair each minority answer with a different opposing answer in the
// same state. Every head must pay at least one error per such pair.
function certify(data,row,r,a){
  const {X,Z,q}=problem(data,row.seed,'validate',row.side)
  const near=row.t.slice(0,16),p=emit({X},lock(near,r.history[2].edges))
  const z=apply(p,Z),cells={}
  for(let i=0;i<q.length;i++){
    const k=z[i];cells[k]??=[[],[]];cells[k][q[i]].push(i)
  }
  const pairs=[]
  for(const [u,v] of Object.values(cells))for(let i=0;i<Math.min(u.length,v.length);i++)pairs.push([u[i],v[i]])
  if(r.ceiling.retain!==q.length-pairs.length||new Set(pairs.flat()).size!==2*pairs.length||
     pairs.some(([i,j])=>q[i]===q[j]||z[i]!==z[j]))throw Error('not a disjoint certificate')
  // Count unsupported errors chargeable to assignment and readout separately.
  const byWindow=[]
  for(const cap of [16,32]){
    const y=Z.map(x=>{
      let d=Infinity,b
      for(const [i,v] of row.t.slice(0,cap)){
        const loss=dist(x,X[i])
        if(loss<d){d=loss;b=v}
      }
      return b
    })
    const hit=sum(q.map((v,i)=>+(y[i]===v)))
    if(hit!==row.arms.nearest[cap/16-1])throw Error('wrong rival')
    const upper=q.length-pairs.length
    const result=a.report.retain.score[cap/16-1]
    byWindow.push({hit,upper,result,head:upper-result,both:pairs.filter(([i,j])=>y[i]===q[i]&&y[j]===q[j]).length})
  }
  return {seed:row.seed,side:row.side,pairs,byWindow}
}
module.exports={certify}
