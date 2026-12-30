'use strict'
const {range}=require('./editor')
function compile(tree,cut=null,sham=false){
  const nodes=[],initial=[],pred={},leaves=[]
  function emit(...op){nodes.push(op);return nodes.length-1}
  const x=emit('input'),z=emit('constant',0)
  for(const [k,[w,b]] of Object.entries(tree)){
    const j=initial.length;initial.push(0)
    const tab=[]
    let offset=0,lim=0
    for(const a of w){
      offset+=Math.max(0,-16*a)
      lim+=16*Math.abs(a)
      for(let p=0;p<=16;p++)tab.push(Math.max(0,-16*a)+p*a)
    }
    const u=emit('combine',emit('read',j),emit('gather',x,tab))
    emit('write',j,u)
    const f=emit('gather',u,range(lim+1).map(i=>+(i>b+offset)))
    pred[k]=emit('compare',z,k===cut?z:f)
  }
  function path(k){
    if(tree[k])return emit('select',pred[k],path(k+'0'),path(k+'1'))
    leaves.push(k)
    return emit('constant',leaves.length-1)
  }
  const v=path('')
  return {initial,nodes,out:sham?emit('combine',v,z):v}
}
// Independent evaluator of the emitted D01 subset. No closure over the search.
function execute(p,row){
  let state=p.initial.slice()
  const v=[]
  for(let i=0;i<row.length;i++){
    const next=state.slice()
    for(let j=0;j<p.nodes.length;j++){
      const [op,a,b,c]=p.nodes[j]
      switch(op){
        case 'input':v[j]=i*17+row[i];break
        case 'read':v[j]=state[a];break
        case 'constant':v[j]=a;break
        case 'write':next[a]=v[b];v[j]=null;break
        case 'gather':v[j]=b[v[a]];break
        case 'combine':v[j]=v[a]+v[b];break
        case 'compare':v[j]=v[a]===v[b];break
        case 'select':v[j]=v[a]?v[b]:v[c];break
        default:throw Error(op)
      }
      if(v[j]===undefined||Number.isNaN(v[j]))throw Error('undefined')
    }
    state=next
  }
  return v[p.out]
}
function fresh(p,paid,Z){
  const counts={}
  const a=JSON.parse(JSON.stringify(p))
  for(const [x,y] of paid){
    const k=execute(a,x)
    counts[k]=(counts[k]||0)+2*y-1
  }
  return Z.map(x=>Number((counts[execute(a,x)]||0)>0))
}
module.exports={compile,execute,fresh}
