// Event-order diagnostic. Standalone ES module, no external dependencies.
function check(x,reason="assertion failed"){ if(!x) throw Error(reason) }
const range=n=>Array.from({length:n},(_,i)=>i)
const sum=a=>a.reduce((x,y)=>x+y,0)
function random(seed){
  let x=seed>>>0
  return n=>{
    x=(x+0x9e3779b9)>>>0
    let z=Math.imul(x^(x>>>16),0x21f0aaad)
    z=Math.imul(z^(z>>>15),0x735a2d97)
    return Math.floor(((z^(z>>>15))>>>0)*n/4294967296)
  }
}
function shuffle(r,list){
  const a=list.slice()
  for(let i=a.length-1;i;i--){
    const j=r(i+1)
    ;[a[i],a[j]]=[a[j],a[i]]
  }
  return a
}
const randomWord=r=>range(20).map(()=>r(10)).join("")
function opening(r){
  return range(8).map(()=>range(10).map(()=>{
    const n=2*r(5)
    return String(n)+(n+1)
  }).join(""))
}
// Host uses successive string searches. Learner uses a delayed finite state.
function host(pattern,word){
  let i=0
  for(const c of pattern){
    i=word.indexOf(c,i)
    if(i<0) return 0
    ++i
  }
  return 1
}
function observe(p,w){
  let i=0
  for(let j=0;j<w.length;j++) if(w[j]===p[i] && ++i===p.length) return 1
  return 0
}
function generate(prefix="",a=[]){
  if(prefix.length>=2) a.push(prefix)
  if(prefix.length<4) for(const i of range(10)){
    if(!prefix.includes(String(i))) generate(prefix+i,a)
  }
  return a
}
const library=generate(),pairs=library.filter(p=>p.length===2)
function practice(h){
  const r=random(h*37+231)
  const blocks=shuffle(r,range(5))
  const signs=blocks.map(()=>r(2))
  const loops=[0,1].map(k=>blocks.map((b,i)=>2*b+(signs[i]^k)).join(""))
  const paths=loops.flatMap(s=>range(5).map(i=>(s+s).slice(i,i+4)))
  const examples=[], edges=[],charge={tested:0}
  // Fit every practice task independently without access to the wiring.
  for(const [j,p] of shuffle(r,paths).entries()){
    const rows=range(48).map(()=>{const x=randomWord(r);return [x,host(p.slice(0,2),x)^(j%2)]})
    const pool=filter(start(pairs),rows,charge)
    examples.push({rows,survivors:pool.map(q=>q.p)})
    if(pool.length===1)edges.push(pool[0].p)
  }
  return {examples,edges,paths,charge}
}
const start=list=>list.map(p=>({p,flip:-1}))
function update(pool,[x,y],meter){
  meter.tested+=pool.length
  return pool.filter(q=>{
    const flip=y^observe(q.p,x)
    if(q.flip===-1)q.flip=flip
    return q.flip===flip
  })
}
function filter(pool,rows,meter){
  for(const row of rows)pool=update(pool,row,meter)
  return pool
}
function prepare(edges,repair=false){
  const set=new Set(edges)
  // Equal marginal mass per length. A quarter goes to unrestricted search.
  const match=p=>{
    for(let i=1;i<p.length;i++)if(!set.has(p.slice(i-1,i+1)))return false
    return true
  }
  const map=new Map(), learned=library.filter(match)
  for(const n of [2,3,4]){
    const count=learned.filter(p=>p.length===n).length
    const all=library.filter(p=>p.length===n)
    for(const p of all) map.set(p,(count ? .25 : 1)/all.length+(match(p) ? .75/count : 0))
  }
  if(repair){
    // Grow at observed endpoints. Permit one new link anywhere in a path.
    // This is a supplied error model, not a learned editing rule.
    const tiers=[[],[],[]]
    function extend(path,errors){
      if(path.length>=2)tiers[errors].push(path)
      if(path.length===4)return
      for(let j=0;j<10;j++){
        if(path.includes(String(j)))continue
        const e=errors+Number(!set.has(path.slice(-1)+j))
        if(e<=1)extend(path+j,e)
      }
    }
    for(let i=0;i<10;i++)extend(String(i),0)
    check(tiers[0].length===learned.length && tiers[0].every(match))
    for(const n of [2,3,4]){
      const all=library.filter(x=>x.length===n)
      for(const p of all)map.set(p,.1/all.length)
      for(const [i,w] of [[0,.65],[1,.25]]){
        let group=tiers[i].filter(x=>x.length===n)
        if(!group.length)group=all
        for(const p of group)map.set(p,map.get(p)+w/group.length)
      }
    }
  }
  return {map,learned}
}
function graph(p){
  // Emit the existing typed VM format. Only two output votes survive fitting.
  const nodes=[]
  function op(...args){ nodes.push(args); return nodes.length-1 }
  const x=op("input"),q=op("read",0)
  let next=q
  for(let i=0;i<p.length;i++){
    const isAt=op("compare",q,op("constant",i))
    const good=op("compare",x,op("constant",Number(p[i])))
    const go=op("select",good,op("constant",i+1),q)
    next=op("select",isAt,go,next)
  }
  op("write",0,next)
  const k=op("select",op("compare",next,op("constant",p.length)),op("constant",1),op("constant",0))
  const out=op("gather",k,[0,1])
  return {initial:[0],nodes,out}
}
function run(g,w){
  let q=0
  const v=[]
  for(let i=0;i<w.length;i++){
    const prev=q
    for(let j=0;j<g.nodes.length;j++){
      const [op,a,b,c]=g.nodes[j]
      switch(op){
      case "input":v[j]=Number(w[i]);break
      case "constant":v[j]=a;break
      case "read":v[j]=prev;break
      case "write":q=v[b];break
      case "compare":v[j]=v[a]===v[b];break
      case "select":v[j]=v[a]?v[b]:v[c];break
      case "gather":v[j]=b[v[a]];break
      default: throw Error(op)
      }
    }
  }
  return v[g.out]
}
function refit(p,rows){
  const g=graph(p), votes=[0,0]
  for(const [x,y] of rows)votes[run(g,x)]+=2*y-1
  g.nodes[g.out][2]=votes.map(v=>Number(v>0))
  return g
}
function choose(pool,map,meter){
  check(pool.length)
  let best=-1, pick
  for(const {p} of pool){
    meter.ranked++
    const w=map.get(p)
    if(w>best || (w===best && p<pick)){best=w;pick=p}
  }
  return pick
}
const meter=()=>({tested:0,ranked:0})
function score(p,rows,test,pattern,sign){
  const g=refit(p,rows)
  const head=g.nodes[g.out][2]
  let hits=0
  for(let i=0;i<test.length;i++){
    const [x,y]=test[i], z=head[observe(p,x)]
    if(i<3)check(run(g,x)===z,"VM")
    hits+=Number(y===z)
  }
  return {p,head,hits,exact:p===pattern && head[0]===sign && head[1]===1-sign}
}
function recompute(rows,prior){
  // Batch scan. Never consume the live pool, query order or its ranking.
  let p,weight=-1,tested=0,ranked=0
  outer:for(const path of library){
    let flip=-1
    for(let i=rows.length-1;i>=0;i--){
      const [x,y]=rows[i]
      tested++
      const v=observe(path,x)^y
      if(flip>=0 && flip!==v)continue outer
      flip=v
    }
    ranked++
    const w=prior.map.get(path)
    if(w>weight || (w===weight && path<p)){p=path;weight=w}
  }
  check(p)
  return {p,tested,ranked}
}
// Retrospective controls. The script sees the same eight observations as
// the learner, plans all eight probes together, then gets no further feedback
// until the final fit. It uses the full repair prior and the SAME offers.
function counter(s,api){
  const {random,randomWord,prepare,library,host,score,recompute,range}=api
  const prior=prepare(s.mem.edges,true)
  const edges=new Set(s.mem.edges)
  const paths=library.map(p=>({
    p, weight:prior.map.get(p),
    misses:range(p.length-1).filter(i=>!edges.has(p.slice(i,i+2))).length
  }))
  const items=[]
  for(const t of s.tasks.filter(t=>t.k===4)){
    const flip=p=>host(p,t.open[0][0])^t.open[0][1]
    const fits=(p,f,rows)=>rows.every(([w,y])=>(host(p,w)^f)===y)
    const initial=paths.map(a=>({...a,f:flip(a.p),id:0})).filter(a=>fits(a.p,a.f,t.open))
    const seed=t.h*10009+t.k*127
    const rng=random(seed+17)
    const probes=[]
    let count=0
    for(let i=0;i<8;i++){
      const total=new Float64Array(1<<i)
      for(const a of initial)total[a.id]+=a.weight
      let best=-1,probe
      for(let j=0;j<32;j++){
        const w=randomWord(rng)
        const one=new Float64Array(total.length)
        for(const a of initial)if(host(a.p,w)^a.f)one[a.id]+=a.weight
        count+=initial.length
        let merit=0
        for(let z=0;z<total.length;z++)if(total[z])merit+=one[z]*(total[z]-one[z])/total[z]
        if(merit>best){best=merit;probe=w}
      }
      for(const a of initial)a.id=(a.id<<1)+(host(a.p,probe)^a.f)
      count+=initial.length
      probes.push(probe)
    }
    const label=x=>host(t.pattern,x)^t.sign
    const blind=t.open.concat(probes.map(x=>[x,label(x)]))
    const batch=recompute(blind,prior)
    const rows=t.open.concat(t.arms.live[3].map(a=>[a[0],a[4]]))
    const survivors=initial.filter(a=>fits(a.p,a.f,rows))
    // Cheap deterministic baseline. Fewest unsupported links, shortest path,
    // lexical order. No target length, switch position, alias or sign hint.
    survivors.sort((a,b)=>a.misses-b.misses||a.p.length-b.p.length||
      (a.p<b.p?-1:a.p>b.p?1:0))
    const first=survivors[0]
    const ties=survivors.filter(a=>a.misses===first.misses&&a.p.length===first.p.length)
    const source=random(seed)
    api.opening(source)
    range(16).forEach(()=>randomWord(source))
    const test=range(512).map(()=>{const x=randomWord(source);return [x,label(x)]})
    const record={h:t.h,twin:t.twin,probes,count,batch,ties:ties.length,
      among:ties.some(a=>a.p===t.pattern),live:t.arms.live[1],cheap:first.p}
    for(const m of [16,32]){
      const tail=m===16?[]:t.tail
      record['cheap'+m]=score(first.p,rows.concat(tail),test,t.pattern,t.sign)
      record['batch'+m]=score(batch.p,blind.concat(tail),test,t.pattern,t.sign)
      record['live'+m]=t.scores[m].live
    }
    items.push(record)
  }
  if(items[0].probes.join()!==items[1].probes.join())throw Error('script depends on replies')
  return items
}
// Final round. Study the query generator, holding ranker and per-step offer
// count fixed. The original ranker is shared.
// A query interleaves a small random set of surviving hypotheses in order.
function design(pool,prior,r,baseline,bill){
  const total=sum(pool.map(x=>prior.map.get(x.p)))
  const acc=[]
  let s=0
  for(const a of pool)acc.push(s+=prior.map.get(a.p))
  function pick(){
    const u=total*r(16777216)/16777216
    let lo=0,hi=acc.length-1
    while(lo<hi){
      const m=(lo+hi)>>1
      if(acc[m]>u)hi=m
      else lo=m+1
      bill.drawSteps++
    }
    return pool[lo].p
  }
  const made=range(16).map((_,i)=>{
    const bundle=range(1+i%4).map(pick)
    let x=""
    while(bundle.length){
      const j=r(bundle.length)
      x+=bundle[j][0]
      bundle[j]=bundle[j].slice(1)
      if(!bundle[j])bundle.splice(j,1)
    }
    while(x.length<20){
      const k=r(1+x.length)
      x=x.slice(0,k)+r(10)+x.slice(k)
    }
    return x
  })
  return baseline.slice(0,16).concat(made)
}
function buyer(open,seed,prior,mode,ask){
  const rng=random(seed),r=random(seed+900900),bill={...meter(),drawSteps:0}
  let pool=filter(start(library),open,bill)
  const initial=choose(pool,prior.map,bill)
  const trace=[]
  for(let i=0;i<8;i++){
    let offers=range(32).map(()=>randomWord(rng))
    if(mode!=="random")offers=design(pool,prior,r,offers,bill)
    let x,prob,gain=-1,where
    const total=sum(pool.map(a=>prior.map.get(a.p)))
    const lead=choose(pool,prior.map,bill)
    for(const [index,w] of offers.entries()){
      let y=0
      for(const a of pool)if(observe(a.p,w)^a.flip)y+=prior.map.get(a.p)
      bill.tested+=pool.length
      const p=Math.min(1,y/total)
      const merit=mode==="first"?Number(index===16):p*(1-p)
      if(merit>gain){gain=merit;x=w;prob=p;where=index}
    }
    check(x.length===20)
    const event=[x,prob,lead,pool.length,where]
    trace.push(event)
    const y=ask(x)
    event.push(y)
    pool=update(pool,[x,y],bill)
  }
  const p=choose(pool,prior.map,bill)
  return {initial,trace,bill,p,left:pool.length,ties:pool.filter(q=>prior.map.get(q.p)===prior.map.get(p)).length}
}
function trial(h,k,twin,mem,prior){
  const seed=h*10009+k*127, r=random(seed)
  const a=mem.paths[twin*5+h%5],b=mem.paths[(1-twin)*5+h%5]
  const pattern=[a.slice(0,2),a.slice(0,2),a.slice(0,3),a,a.slice(0,2)+b.slice(2)][k]
  const sign=(h%2)^Number(k===1)
  const label=x=>host(pattern,x)^sign
  const open=opening(r).map(x=>[x,label(x)])
  const tail=range(16).map(()=>{const x=randomWord(r);return [x,label(x)]})
  const arms={}
  for(const mode of ["live","random","first"]){
    const rows=open.slice()
    arms[mode]=buyer(open,seed+17,prior,mode,x=>{
      check(rows.length<16)
      const y=label(x)
      rows.push([x,y])
      return y
    })
    check(rows.length===16 && arms.live.initial===arms[mode].initial)
  }
  const test=range(512).map(()=>{const x=randomWord(r);return [x,label(x)]})
  const scores={},cost={}
  for(const m of [16,32]){
    const rows=name=>open.concat(arms[name].trace.map(e=>[e[0],e[5]]),m===16?[]:tail)
    const read=(p,name="live")=>score(p,rows(name),test,pattern,sign)
    const result={}
    for(const [key,a] of Object.entries(arms))result[key]=read(a.p,key)
    cost[m]=recompute(rows("live"),prior)
    result.restart=read(cost[m].p)
    if(m===16)check(result.restart.p===arms.live.p)
    const p=arms.live.p
    result.cut=read(p[0]+p.slice(2))
    result.restore=read(p)
    check(JSON.stringify(result.live)===JSON.stringify(result.restore))
    scores[m]=result
  }
  return {h,k,twin,pattern,sign,open,tail,arms,cost,scores}
}
function finalStudy(h){
  const mem=practice(h),prior=prepare(mem.edges,true)
  const tasks=[]
  for(const k of range(5)){
    const pair=[0,1].map(t=>trial(h,k,t,mem,prior))
    check(JSON.stringify(pair[0].open)===JSON.stringify(pair[1].open))
    for(const mode in pair[0].arms){
      const [a,b]=pair.map(t=>t.arms[mode])
      check(a.initial===b.initial && JSON.stringify(a.trace[0].slice(0,5))===JSON.stringify(b.trace[0].slice(0,5)))
    }
    tasks.push(...pair)
  }
  // Run the previously tested opening-conditioned blind schedule on the
  // same fresh crossed tasks. No subsequent label can affect the schedule.
  const brief=tasks.map(t=>({...t,arms:{live:[t.arms.live.initial,t.arms.live.p,t.arms.live.bill,
    t.arms.live.trace.map(e=>[e[0],e[1],e[2],e[3],e[5]])]}}))
  const controls=counter({tasks:brief,mem},{random,randomWord,prepare,library,host,score,recompute,range,opening,graph})
  for(const c of controls){
    const t=tasks.find(t=>t.k===4&&t.twin===c.twin)
    for(const m of [16,32]){
      t.scores[m].blind=c["batch"+m]
      t.scores[m].cheap=c["cheap"+m]
    }
  }
  return {h,mem,tasks,controls}
}
function reduceStudies(series){
  const H=series.length
  const r=random(872)
  const samples=range(20000).map(()=>range(H).map(()=>r(H)))
  const average=a=>sum(a)/a.length
  const stat=x=>{
    const a=samples.map(ids=>average(ids.map(i=>x[i]))).sort((a,b)=>a-b)
    return [average(x),a[499],a[19499],Math.min(...x)].map(z=>Number(z.toFixed(6)))
  }
  const report={}
  for(const k of range(5)){
    const pairs=series.map(s=>s.tasks.filter(t=>t.k===k))
    const grp=pairs.flat()
    const out={}
    for(const m of [16,32]){
      const names=Object.keys(grp[0].scores[m])
      const get=name=>pairs.map(pt=>average(pt.map(t=>t.scores[m][name].hits/512)))
      const live=get("live")
      for(const key of names){
        const q=get(key)
        out[key+m]={accuracy:stat(q),exact:grp.filter(t=>t.scores[m][key].exact).length,
          liveMinus:stat(live.map((v,i)=>v-q[i]))}
      }
    }
    out.work={}
    for(const key of Object.keys(grp[0].arms)){
      out.work[key]=sum(grp.map(t=>t.arms[key].bill.tested))
    }
    out.work.cold16=sum(grp.map(t=>t.cost[16].tested))
    out.work.cold32=sum(grp.map(t=>t.cost[32].tested))
    out.unique=grp.filter(t=>{
      const a=t.arms.live
      return a.trace[7][3]===1
    }).length // unique BEFORE purchase 16
    report[['known','relabel','triple','four','cross'][k]]=out
  }
  return {histories:H,edges:series.map(s=>s.mem.edges.length),report}
}

// Reproduce with node design.mjs H or node design.mjs summary H1.json H2.json ...
if(typeof process!=="undefined" && process.argv[2]){
  if(process.argv[2]==="summary"){
    const {readFileSync}=await import("node:fs")
    console.log(JSON.stringify(reduceStudies(process.argv.slice(3).map(f=>JSON.parse(readFileSync(f,"utf8"))))))
  }else{
    console.log(JSON.stringify(finalStudy(Number(process.argv[2]))))
  }
}
export {finalStudy,graph,run,refit,reduceStudies}
