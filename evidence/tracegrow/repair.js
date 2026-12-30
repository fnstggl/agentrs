'use strict'
const {range,sum}=require('./editor')
const {problem}=require('./practice')
const {prep,error,route,lock,revise,refit}=require('./regions')
const {emit}=require('./emit')
function second(data,row,v){
  const {X,labels,Z,q}=problem(data,row.seed,'validate',row.side)
  if(!row.t.every(([i,y])=>labels[i]===y))throw Error('changed tape')
  const P=prep(X),test=Z.map(x=>X.map(z=>error(x,z))),s=row.t.slice(0,16)
  const history=[]
  let prev=[]
  for(const n of [8,12,16]){
    const a=revise(P,s.slice(0,n),v,prev,'learn')
    history.push(a);prev=a.edges
  }
  const cold=revise(P,s,v,[],'learn')
  const base=revise(P,s,v,[],'nearest')
  const scores={},ceiling={},shapes={}
  const read=(name,b,late=false)=>{
    const p=late?null:emit(P,b)
    shapes[name]=[b.length,p?.nodes.length??null]
    const oracle={}
    test.forEach((d,i)=>{
      const k=route(b,d)
      oracle[k]??=[0,0]
      oracle[k][q[i]]++
    })
    ceiling[name]=sum(Object.values(oracle).map(a=>Math.max(...a)))
    scores[name]=[16,32].map(n=>{
      if(n===16&&late)return null
      const f=refit(P,b,row.t.slice(0,n))
      return sum(test.map((d,i)=>+(f(d)===q[i])))
    })
  }
  read('retain',lock(s,prev))
  read('erase',lock(s,cold.edges))
  read('neighbor',lock(s,base.edges))
  read('cut',lock(s,[]))
  read('all32',lock(row.t,[]),true)
  read('rebuilt32',lock(row.t,revise(P,row.t,v,[],'learn').edges),true)
  return {seed:row.seed,side:row.side,history,cold,base,scores,ceiling,shapes}
}
module.exports={second}
