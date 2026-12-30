'use strict'
const assert=require('node:assert/strict')
const {route,run,quotient}=require('./conditional')
const {distinguish,A,B,past}=require('./proof')
const F=require('./fit')
function example(m){
  const history=[]
  let record
  const d=run([A,B],past,2,4,s=>{history.push('commit');record=JSON.parse(s)},w=>{
    history.push('buy')
    assert.deepEqual(w,record.w)
    return F.forecast(m,w)
  })
  assert.deepEqual(history,['commit','buy'])
  return {record,d}
}
const pair=[example(A),example(B)]
assert.deepEqual(pair[0].record,pair[1].record)
assert.notEqual(pair[0].d.lock,pair[1].d.lock)
assert.equal(run([A,B],past,2,1,()=>{},()=>assert.fail()).declined,'no single word within limit')
assert.equal(run([A,B],past,2,4,()=>{},()=>[0,3,0]).declined,'reply outside support')
assert.equal(run([A,B],past,2,4,()=>{},()=>assert.fail(),1).declined,'censored')
assert.equal(run([A,B],past,1,4,()=>{},()=>assert.fail()).declined,'state limit')
assert.throws(()=>route([A,B],[[[0],[0,1]]],3,4))
const same={labels:[0,1,1,2],graph:[[1,0,0,0],[0,2,1,1],[0,1,2,1],[3,3,3,3]]}
assert.deepEqual(quotient(same),A)
assert.equal(route([same,A],[[[0],[0,1]]],3,4).w,null)
const models=[]
for(let i=0;i<16;i++)models.push({labels:[0,1],graph:[0,1].map(s=>[(i>>2*s)&1,(i>>(2*s+1))&1,s,s])})
const words=[[]]
for(let w of words)if(w.length<5)for(let a=0;a<4;a++)words.push([...w,a])
let cases=0,covered=0,stops=0,declines=0,firstInformativeFails=0
for(let i=0;i<16;i++)for(let j=i+1;j<16;j++)for(const word of [[],[0],[1],[0,1]]){
  const a=models[i],b=models[j],p=F.forecast(a,word)
  if(String(p)!==String(F.forecast(b,word)))continue
  const tape=[[word,p]],plan=route([a,b],tape,2,5)
  let best=Infinity,first=null
  const different=distinguish(a,b)!==null
  for(let w of [null,...words]){
    if(different&&(w===null||String(F.forecast(a,w))===String(F.forecast(b,w))))continue
    if(different&&first===null)first=w
    if([a,b].every(m=>{
      const mod={graph:m.graph,labels:F.refit(m.graph,w===null?tape:tape.concat([[w,F.forecast(m,w)]]))}
      return distinguish(m,mod)===null
    })){best=w===null?-1:w.length;break}
  }
  assert.equal(plan.w===null?-1:plan.w?.length??Infinity,best)
  cases++
  if(!plan.paths){declines++;continue}
  if(best===-1)stops++
  if(first&&best>first.length)firstInformativeFails++
  for(const m of [a,b]){
    const d=run([a,b],tape,2,5,()=>{},w=>F.forecast(m,w))
    assert.equal(distinguish(m,{graph:JSON.parse(d.lock),labels:d.program.nodes[6][2]}),null)
    covered++
  }
}
console.log(JSON.stringify({cases,stops,declines,covered,firstInformativeFails,pair}))
