'use strict'
// Synthesize a transaction from rival forecasts. Branch on the actual
// response before locking. Certify every continuation, or decline.
const {forecast,refit,states,program}=require('./fit')
function ok(x){if(!x)throw Error('invalid transaction')}
// Minimal accessible states, including the reset state. Return canonical
// rows in breadth-first order. This erases every internal model id.
function quotient(m){
  ok(m.graph.length===m.labels.length&&m.labels.length>0)
  let colors=m.labels.slice(),reps=[]
  for(const i of colors)ok(Number.isInteger(i)&&i>=0&&i<4)
  for(;;){
    const d=new Map()
    reps=[]
    const next=m.graph.map((row,i)=>{
      ok(row.length===4&&row.every(s=>Number.isInteger(s)&&s>=0&&s<colors.length))
      const key=[colors[i],...row.map(s=>colors[s])].join()
      if(!d.has(key)){d.set(key,d.size);reps.push(i)}
      return d.get(key)
    })
    const done=next.every((v,i)=>v===colors[i])
    colors=next
    if(done)break
  }
  const ids=new Map([[colors[0],0]]),graph=[],labels=[]
  for(const s of ids.keys()){
    graph.push(m.graph[reps[s]].map(i=>{
      const t=colors[i]
      if(!ids.has(t))ids.set(t,ids.size)
      return ids.get(t)
    }))
    labels.push(m.labels[reps[s]])
  }
  return {graph,labels}
}
// Every distinct behavior must receive a distinct reply before refit,
// and each non-default state must be visited for a frequency readout.
// Track these obligations directly rather than scoring mutual information.
function route(bank,past,cap,depth,budget=50000){
  ok(bank.length&&Number.isSafeInteger(cap)&&cap>=1&&cap<=32&&
     Number.isSafeInteger(depth)&&depth>=0&&depth<4096&&
     Number.isSafeInteger(budget)&&budget>0)
  const models=[...new Set(bank.map(m=>JSON.stringify(quotient(m))))].sort().map(s=>JSON.parse(s))
  const bill={classes:models.length,expanded:0,edges:0,merges:0}
  for(const m of models){
    for(const [w,y] of past)ok(JSON.stringify(forecast(m,w))===JSON.stringify(y))
    if(m.graph.length>cap)return {reason:'state limit',bill}
  }
  const todo=models.map(m=>{
    const left=new Set(m.labels.flatMap((v,i)=>v?[i]:[]))
    for(const [w] of past)for(const s of states(m.graph,w))left.delete(s)
    return [...left].reduce((a,i)=>a|(1<<i),0)
  })
  function leaf(w){
    const paths=models.map(m=>{
      const y=w===null?null:forecast(m,w)
      const fit=refit(m.graph,w===null?past:[...past,[w,y]])
      ok(JSON.stringify(fit)===JSON.stringify(m.labels))
      return {y,g:m.graph}
    })
    ok(new Set(paths.map(t=>JSON.stringify(t.y))).size===paths.length)
    return {w,paths,bill}
  }
  if(models.length===1&&!todo.some(Boolean))return leaf(null)
  const first=models.map(()=>0),queue=[],seen=new Set()
  function add(q,part,missing,word){
    const ids=new Map()
    const groups=q.map((v,i)=>{
      const key=4*part[i]+models[i].labels[v]
      if(!ids.has(key))ids.set(key,ids.size)
      return ids.get(key)
    })
    const mask=missing.map((v,i)=>v&~(1<<q[i]))
    if(ids.size===q.length&&!mask.some(Boolean))return leaf(word)
    const key=[...q,...groups,...mask].join()
    if(seen.has(key)){bill.merges++;return}
    seen.add(key)
    queue.push({q,groups,mask,word})
  }
  let hit=add(first,first,todo,[])
  if(hit)return hit
  for(const {q,groups,mask,word} of queue){
    if(word.length>=depth)break
    if(bill.expanded===budget)return {reason:'censored',bill}
    bill.expanded++
    for(let a=0;a<4;a++){
      bill.edges+=models.length
      hit=add(q.map((v,i)=>models[i].graph[v][a]),groups,mask,[...word,a])
      if(hit)return hit
    }
  }
  return {reason:'no single word within limit',bill}
}
function run(bank,past,cap,depth,commit,buy,budget){
  const plan=route(bank,past,cap,depth,budget)
  const tape=structuredClone(past)
  commit(JSON.stringify(plan))
  if(!plan.paths)return {declined:plan.reason}
  const w=plan.w
  const y=w===null?null:buy(w.slice())
  if(w!==null){
    ok(Array.isArray(y)&&y.length===w.length+1&&y.every(v=>Number.isInteger(v)&&v>=0&&v<4))
    tape.push([w,y])
  }
  const path=plan.paths.find(t=>JSON.stringify(t.y)===JSON.stringify(y))
  if(!path)return {declined:'reply outside support',tape}
  const lock=JSON.stringify(path.g)
  return {lock,tape,program:program(path.g,refit(path.g,tape))}
}
module.exports={route,run,quotient}
