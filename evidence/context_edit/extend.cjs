// Take a candidate produced by a direct solver. Retain alternative
// derivations for a future edit even when the current function is unique.
const {compile,key,witnesses,predict}=require('./distinguish.cjs')
const byPair=([a,b],[c,d])=>Math.min(a,b)-Math.min(c,d)
function wire(g,layer,i,j) {
  const swap=x=>x===i?j:x===j?i:x
  return g.map((edges,t)=>edges.map(([a,b])=>
    t===layer?[swap(a),swap(b),0]:[a,b,0]).sort(byPair))
}
function *neighbors(g) {
  yield wire(g,-1,-1,-1)
  for(let t=0;t<g.length;t++) for(let i=0;i<8;i++)
    for(let j=0;j<i;j++) yield wire(g,t,i,j)
}
function delay(g,m) {
  if(!Number.isInteger(m)||m<0||m>=16) throw Error('delay mask')
  return g.map((s,t)=>s.map(([a,b],i)=>[a,b,t===g.length-1?(m>>i)&1:0]))
}
function safeKey(c) {
  // Final slots are named by ascending smaller endpoint. A single-lag
  // intervention changes only its own two outputs. Record the changes
  // by slot. Include inactive columns only in the baseline.
  let edits=[]
  for (let i=0;i<8;i++) {
    const [other,x,y,test]=c.open[i]
    if(i>other) continue
    edits.push(test ? key([[BigInt(i),BigInt(other),x,y,test]]) : '-')
  }
  return key(c.columns)+'|'+edits.join('|')
}
const equal=(a,b)=>a.length===b.length && a.every((v,i)=>v===b[i])
function consistent(c,tape) {
  return tape.every(({waves,out})=>equal(predict(c,waves),out))
}
function expand(seed,tape,method='safe') {
  if(seed.some(s=>s.some(e=>e[2]!==0))) throw Error('need direct seed')
  if(!['safe','closed','all'].includes(method)) throw Error('method')
  const bill={direct:0,miss:0,reused:0,parents:0,edits:0,rejected:0,duplicates:0}
  const reps=new Set(), survivors=new Map()
  for(const g of neighbors(seed)) {
    const c=compile(g)
    bill.direct++
    // Only identical-wave trials constrain the no-delay version.
    if (!consistent(c,tape.filter(r=>equal(...r.waves)))) {bill.miss++;continue}
    const id=method==='safe'?safeKey(c):method==='closed'?key(c.columns):bill.direct
    if(reps.has(id)){bill.reused++;continue}
    reps.add(id)
    bill.parents++
    for(let mask=0;mask<16;mask++) {
      const edited=delay(g,mask), candidate=compile(edited)
      bill.edits++
      if(!consistent(candidate,tape)) {bill.rejected++;continue}
      const k=key(candidate.columns)
      if(survivors.has(k)) {bill.duplicates++;continue}
      survivors.set(k,{g:edited,c:candidate})
    }
  }
  return {survivors,bill}
}
function choose(survivors) {
  const s=[...survivors.values()]
  if(s.length<2) return null
  const options=new Map()
  for(let i=1;i<s.length;i++) for(const w of witnesses(s[0].c,s[i].c))
    options.set(JSON.stringify(w),w)
  let chosen=null, best=Infinity
  let work=0
  for(const w of options.values()) {
    const outputs=s.map(({c})=>predict(c,w))
    work+=outputs.length
    const groups=new Map()
    let expected=0
    for(const pred of outputs) {
      const y=pred.join(',')
      const n=groups.get(y)||0
      expected+=2*n+1
      groups.set(y,n+1)
    }
    if(expected<best) {
      chosen={waves:w,outputs,classes:groups.size}
      best=expected
    }
  }
  if(!chosen || chosen.classes<2) throw Error('unseparated distinct functions')
  return {...chosen,work}
}
function filter(survivors,proposal,out) {
  if(survivors.size!==proposal.outputs.length) throw Error('population changed')
  return new Map([...survivors].filter((entry,i)=>equal(out,proposal.outputs[i])))
}
module.exports={expand,delay,wire,choose,filter,safeKey,equal}
