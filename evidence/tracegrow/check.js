'use strict'
const {sum,range}=require('./editor')
const {problem}=require('./practice')
const {prep,lock,route,error}=require('./regions')
const {emit}=require('./emit')
function certain(x){if(!x)throw Error('bad reconstruction')}
function apply(p,X){
  const {initial,nodes,out}=p
  const v=[],a=initial.slice(),b=initial.slice()
  return X.map(x=>{
    a.fill(0)
    for(let i=0;i<64;i++){
      for(let k=0;k<nodes.length;k++){
        const o=nodes[k]
        switch(o[0]){
          case 'constant':v[k]=o[1];break
          case 'input':v[k]=17*i+x[i];break
          case 'write':b[o[1]]=v[o[2]];break
          case 'read':v[k]=a[o[1]];break
          case 'affine':v[k]=v[o[1]]*o[2]+o[3];break
          case 'combine':v[k]=v[o[1]]+v[o[2]];break
          case 'compare':v[k]=v[o[1]]===v[o[2]];break
          case 'select':v[k]=v[o[1]]?v[o[2]]:v[o[3]];break
          case 'gather':v[k]=o[2][v[o[1]]];certain(Number.isInteger(v[k]));break
          default:throw Error('unexpected op')
        }
      }
      for(let j=0;j<a.length;j++)a[j]=b[j]
    }
    return v[out]
  })
}
function check(data,row,r){
  const {X,Z,q}=problem(data,row.seed,'validate',row.side),P=prep(X),a=row.t.slice(0,16)
  const edges=r.history[2].edges
  const slots=a.map(x=>x[0]).sort((a,b)=>a-b)
  const all=X.concat(Z)
  let report={}
  for(const [k,extra] of [['retain',edges],['cut',[]],['sham',edges],['restore',edges]]){
    const t=lock(a,extra),g=JSON.parse(JSON.stringify(emit(P,t,k==='sham')))
    const results=apply(g,all)
    certain(results.every((u,i)=>slots[u]===route(t,X.map(z=>error(z,all[i])))))
    const test=results.slice(X.length)
    const score=[],outputs=[]
    for(const n of [16,32]){
      const counts=Array(16).fill(0)
      for(const [i,y] of row.t.slice(0,n))counts[results[i]]+=y?1:-1
      const y=test.map(i=>Number(counts[i]>0))
      score.push(sum(y.map((z,j)=>+(z===q[j]))))
      outputs.push(y.join(''))
    }
    certain(String(score)===String(r.scores[k==='cut'?'cut':'retain']))
    if(k==='sham'||k==='restore')certain(String(outputs)===String(report.retain.outputs))
    report[k]={score,outputs}
  }
  const [before,after]=report.retain.outputs
  const fixes=sum(q.map((y,i)=>+(+before[i]!==y&&+after[i]===y)))
  const breaks=sum(q.map((y,i)=>+(+before[i]===y&&+after[i]!==y)))
  return {seed:row.seed,side:row.side,fixes,breaks,report}
}
module.exports={apply,check}
