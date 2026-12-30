// Independent scalar implementation. Fixtures only. No campaign sources.
const {compile,predict,key,separate}=require('./distinguish.cjs')
const {expand,delay,wire,choose,filter,equal}=require('./extend.cjs')
function check(v,label){if(!v) throw Error(label)}
function evaluate(g,waves) {
  const memory=[]
  let result
  for(const row of waves) {
    result=row.slice()
    let t=0
    for(const stage of g) for(const [a,b,lag] of stage) {
      const now=result[a]>result[b]
      if(lag?memory[t]:now) [result[a],result[b]]=[result[b],result[a]]
      memory[t++]=now
    }
  }
  return result
}
function fixture() {
  let state=19875261
  const next=n=>{
    state^=state<<13;state^=state>>>17;state^=state<<5
    return (state>>>0)%n
  }
  function order(){
    const a=[0,1,2,3,4,5,6,7]
    for(let i=7;i>0;i--) {
      const j=next(i+1)
      ;[a[i],a[j]]=[a[j],a[i]]
    }
    return a
  }
  function direct(depth) {
    return Array.from({length:depth},()=>{
      const a=order()
      return [0,2,4,6].map(i=>[a[i],a[i+1],0])
    })
  }
  return {order,direct,next}
}
function run() {
  const {order,direct,next}=fixture()
  let queries=0, distinguishable=0, equivalent=0
  for(let i=0;i<1024;i++) {
    const g=delay(direct(1+next(4)),next(16))
    const h=i%5===0?g:i%2===0?delay(g,next(16)):delay(direct(1+next(4)),next(16))
    const c=compile(g),d=compile(h)
    for(let t=2;t<=4;t++) for(let j=0;j<6;j++) {
      const w=Array.from({length:t},()=>j%2?order():Array.from({length:8},()=>next(8)))
      check(equal(predict(c,w),evaluate(g,w)),'scalar mismatch')
      queries++
    }
    const z=separate(c,d)
    if(z) {
      check(!equal(evaluate(g,z),evaluate(h,z)),'bad separator')
      distinguishable++
    } else {
      check(key(c.columns)===key(d.columns),'key mismatch')
      equivalent++
    }
  }
  // Two layers. Only the second layer is editable for delay. An internal
  // orientation change is invisible until the selector reads a past wave.
  const row=[[0,1,0],[2,3,0],[4,5,0],[6,7,0]], seed=[row,row]
  const reversed=wire(seed,0,0,1)
  check(!separate(compile(seed),compile(reversed)),'closed inequivalence')
  const target=delay(reversed,1)
  const witness=separate(compile(seed),compile(target))
  check(witness&&!equal(evaluate(seed,witness),evaluate(target,witness)),'delayed equivalence')
  const prefix=Array.from({length:8},(_,i)=>{
    const p=i?order():Array(8).fill(0)
    return {waves:[p,p],out:evaluate(target,[p,p])}
  })
  const goal=key(compile(target).columns)
  const report={queries,distinguishable,equivalent,witness,
    original:evaluate(seed,witness),edited:evaluate(target,witness)}
  for(const method of ['closed','safe','all']) {
    const {survivors,bill}=expand(seed,prefix,method)
    const retained=survivors.has(goal)
    let pop=survivors
    const log=[]
    while(pop.size>1&&log.length<8) {
      const proposal=choose(pop)
      let i=0
      for(const {g} of pop.values()) check(equal(evaluate(g,proposal.waves),proposal.outputs[i++]),'forecast')
      const reply=evaluate(target,proposal.waves)
      const after=filter(pop,proposal,reply)
      check(after.size<pop.size,'no progress')
      log.push({before:pop.size,...proposal,reply,after:after.size})
      pop=after
    }
    report[method]={bill,retained,count:survivors.size,log,remaining:pop.size,correct:pop.size===1&&pop.has(goal)}
    check(method==='closed'?!retained:report[method].correct,'extension loss')
  }
  let cases=0,parents=0,raw=0,classes=0
  for(let i=0;i<24;i++) {
    const g=direct(1+i%4)
    const a=Array.from({length:i%3},()=>{const p=order();return {waves:[p,p],out:evaluate(g,[p,p])}})
    const one=expand(g,a), all=expand(g,a,'all')
    check(one.survivors.size===all.survivors.size&&
         [...one.survivors.keys()].every(k=>all.survivors.has(k)),'lost function')
    cases++
    parents+=one.bill.parents
    raw+=all.bill.parents
    classes+=all.survivors.size
  }
  report.exhaustion={cases,parents,raw,classes}
  return report
}
module.exports={run}
