'use strict'
const F=require('./fit'), assert=require('node:assert/strict')
const A={graph:[[1,0,0,0],[0,1,1,1]],labels:[0,1]}, B={graph:[[0,1,0,0],[1,0,1,1]],labels:[0,1]}
const past=[[[2],[0,0]]], goals=[[2,0],[2,1]], offers=[[1],[0],[0,1],[0,0,1],[0,1,0]]
function distinguish(a,b){
  const q=[[0,0,[]]],seen=new Set()
  for(const [i,j,w] of q){
    if(seen.has(i+','+j))continue
    seen.add(i+','+j)
    if(a.labels[i]!==b.labels[j])return w
    for(let k=0;k<4;k++)q.push([a.graph[i][k],b.graph[j][k],[...w,k]])
  }
  return null
}
function test(){
  const r=F.plan([A,B],past,goals,offers,3)
  const t=r.trials[r.selected]
  assert.deepEqual(t.w,[0,0,1])
  const events=[A,B].map(m=>{
    const d=F.deploy(r,past,w=>F.forecast(m,w))
    const fitted={graph:JSON.parse(d.lock),labels:d.program.nodes[6][2]}
    for(let w of goals)assert.equal(F.forecast(m,w).at(-1),F.forecast(fitted,w).at(-1))
    return {...d,error:distinguish(m,fitted)}
  })
  assert.deepEqual(events[0].lock,events[1].lock)
  assert(events.some(e=>e.error))
  assert(F.deploy(r,past,()=>[0,3,3,3]).contradiction)
  assert(F.deploy(F.plan([A,B],past,goals,offers,3,1),past,()=>assert.fail()).censored)
  assert.equal(F.deploy(F.plan([A],past,[[2]],[],1),past,()=>assert.fail()).w,null)
  assert.throws(()=>F.synthesize([A],[[[0],[0,0]]],goals,[[]],2))
  assert.equal(F.plan([A,B],past,goals,offers,2).selected,-1)
  // Brute force over all two-letter transition tables through two states.
  // Other letters are never pressed in this check. Don't use F for scoring.
  const tables=[]
  for(let n=1;n<=2;n++)for(let i=0;i<n**(2*n);i++)
    tables.push(Array.from({length:n},(_,s)=>[0,1].map(k=>Math.floor(i/n**(2*s+k))%n).concat(0,0)))
  function path(g,w){
    const q=[0]
    for(const a of w)q.push(g[q[q.length-1]][a])
    return q
  }
  let cases=0,pass=0,fail=0
  for(const g of tables)for(const h of tables)for(const ask of [[0,0],[0,1],[1,0],[1,1]]){
    const want=[[0],[1],[0,1],[1,0]],models=[g,h].map(graph=>({graph,labels:[0,1].slice(0,graph.length)}))
    const best=tables.find(t=>[g,h].every(machine=>{
      const votes=[0,0], observed=path(machine,ask)
      path(t,ask).forEach((s,i)=>votes[s]+=2*observed[i]-1)
      return want.every(w=>Number(votes[path(t,w).at(-1)]>0)===path(machine,w).at(-1))
    }))
    const out=F.synthesize(models,[],want,[[ask]],2)
    assert(!out.censored)
    assert.equal(best?.length,out.graph?.length)
    cases++
    if(best)pass++;else fail++
  }
  return {r,events,cases,pass,fail}
}
if(require.main===module)console.log(JSON.stringify(test()))
module.exports={distinguish,A,B,past,goals,offers}
