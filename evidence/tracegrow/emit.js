'use strict'
const {range}=require('./editor')
// Collapse each borrowed region to its anchor slot, not a label.
function emit(P,branch,sham=false){
  const slots=branch.filter(([i,j])=>i===j).map(x=>x[0])
  const nodes=[],initial=[]
  const add=(...ops)=>{nodes.push(ops);return nodes.length-1}
  const x=add('input'),zero=add('constant',0),bound=13*64
  let best,winner
  const test=range(2*bound+1).map(i=>+(i<bound))
  for(const [i,j] of branch){
    const slot=slots.indexOf(j)
    if(slot===-1)throw Error('dangling edge')
    const tab=P.X[i].flatMap(v=>range(17).map(u=>Math.round((u-v)**2/20)))
    const cur=add('combine',add('read',initial.length),add('gather',x,tab))
    add('write',initial.length,cur)
    const to=add('constant',slot)
    if(!initial.length){best=cur;winner=to}
    else{
      const diff=add('combine',cur,add('affine',best,-1,bound))
      const stay=add('compare',add('gather',diff,test),zero)
      best=add('select',stay,best,cur)
      winner=add('select',stay,winner,to)
    }
    initial.push(0)
  }
  if(sham)winner=add('combine',winner,zero)
  const fee=nodes.length+sumTables(nodes)
  if(nodes.length>256||fee>65536||initial.length>32)throw Error('D01 cap')
  return {initial,nodes,out:winner}
}
function sumTables(nodes){return nodes.reduce((s,t)=>s+(t[0]==='gather'?t[2].length:0),0)}
module.exports={emit}
