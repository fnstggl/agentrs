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
function blind(prior,r){
  // Learn a script from the induced paths. Pool both label conventions.
  const paths=prior.learned.length?prior.learned:pairs
  const models=paths.flatMap(p=>[0,1].map(b=>({p,b,code:0})))
  let tested=0
  const script=range(8).map(()=>{
    let best=-1,word
    for(let j=0;j<96;j++){
      const x=randomWord(r),m=new Map()
      let gain=0
      for(const a of models){
        const v=observe(a.p,x)^a.b
        tested++
        if(!m.has(a.code))m.set(a.code,[0,0])
        const u=m.get(a.code)
        gain+=u[1-v]
        u[v]++
      }
      if(gain>best){best=gain;word=x}
    }
    for(const a of models)a.code=2*a.code+(observe(a.p,word)^a.b)
    tested+=models.length
    return word
  })
  return {script,tested}
}
const meter=()=>({tested:0,ranked:0})
function buy(open,seed,prior,script,ask){
  const rng=random(seed),bill=meter()
  let pool=filter(start(library),open,bill)
  const initial=choose(pool,prior.map,bill)
  const trace=[]
  for(let i=0;i<8;i++){
    const offers=range(32).map(()=>randomWord(rng))
    let x,prob,gain=-1
    const total=sum(pool.map(a=>prior.map.get(a.p)))
    for(const w of script?[script[i]]:offers){
      let y=0
      for(const a of pool)if(observe(a.p,w)^a.flip)y+=prior.map.get(a.p)
      bill.tested+=pool.length
      const p=Math.min(1,y/total)
      if(p*(1-p)>gain){gain=p*(1-p);x=w;prob=p}
    }
    const lead=choose(pool,prior.map,bill)
    trace.push({x,prob,lead,size:pool.length})
    const reply=ask(x)
    pool=update(pool,[x,reply],bill)
  }
  return {initial,trace,bill,p:choose(pool,prior.map,bill)}
}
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
function task(h,k,twin,practiceInfo,priors,script){
  const seed=h*10009+k*127, r=random(seed)
  const a=practiceInfo.paths[twin*5+h%5],b=practiceInfo.paths[(1-twin)*5+h%5]
  const pattern=[a.slice(0,2),a.slice(0,2),a.slice(0,3),a,a.slice(0,2)+b.slice(2)][k]
  const sign=(h%2)^Number(k===1)
  const label=x=>host(pattern,x)^sign
  const open=opening(r).map(x=>[x,label(x)])
  const tail=range(16).map(()=>{const x=randomWord(r);return [x,label(x)]})

  const arms={}
  for(const mode of ["live","blind","uniform","rewired","rigid"]){
    const prior=priors[mode==="blind"?"live":mode]
    const rows=open.slice()
    const buyResult=buy(open,seed+17,prior,mode==="blind"?script:null,x=>{
      check(rows.length<16)
      const y=label(x)
      rows.push([x,y])
      return y
    })
    check(rows.length===16)
    arms[mode]={...buyResult,rows}
  }
  check(arms.live.initial===arms.blind.initial)
  const test=range(512).map(()=>{const x=randomWord(r);return [x,label(x)]})
  const scores={},cost={}
  const live=arms.live
  const dead=live.p.slice(0,1)+live.p.slice(2)
  for(const m of [16,32]){
    const rows=live.rows.concat(m===16?[]:tail)
    const read=p=>score(p,rows,test,pattern,sign)
    const result={}
    for(const mode of Object.keys(arms)){
      const arm=arms[mode]
      result[mode]=score(arm.p,arm.rows.concat(m===16?[]:tail),test,pattern,sign)
    }
    for(const key of ["live","rewired","uniform","rigid"]){
      const cold=recompute(rows,priors[key])
      cost[key+m]=cold
      result[key+"_batch"]=read(cold.p)
    }
    result.cut=read(dead)
    result.restore=read(live.p)
    result.open=read(live.initial)
    check(JSON.stringify(result.live)===JSON.stringify(result.restore))
    if(m===16) check(JSON.stringify(result.live)===JSON.stringify(result.live_batch))
    scores[m]=result
  }
  const brief={}
  for(const [key,a] of Object.entries(arms)){
    // Offers are deterministically replayable. Store answers, pre-action
    // beliefs and commitments. Blind words are in the practice record.
    brief[key]=[a.initial,a.p,a.bill,a.trace.map((v,i)=>[v.x,v.prob,v.lead,v.size,a.rows[8+i][1]])]
  }
  return {h,k,twin,pattern,sign,arms:brief,open,tail,scores,cost}
}
function study(h){
  const mem=practice(h)
  const perm=shuffle(random(391*h+42),range(10))
  const rewired=mem.edges.map(s=>String(perm[s[0]])+perm[s[1]])
  const priors={live:prepare(mem.edges,true),uniform:prepare([]),rewired:prepare(rewired,true),rigid:prepare(mem.edges)}
  const fixed=blind(priors.live,random(2003*h+17))
  const tasks=[]
  for(const k of range(5)){
    const pair=[0,1].map(t=>task(h,k,t,mem,priors,fixed.script))
    for(const mode of ["live","blind","uniform","rewired","rigid"]){
      const [a,b]=pair.map(t=>t.arms[mode])
      check(a[0]===b[0])
      check(JSON.stringify(pair[0].open)===JSON.stringify(pair[1].open))
      check(JSON.stringify(a[3][0].slice(0,4))===JSON.stringify(b[3][0].slice(0,4)))
    }
    tasks.push(...pair)
  }
  return {h,mem,rewired,fixed,tasks}
}
function reduceStudies(series){
  const H=series.length
  const r=random(870)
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
      out.work[key]=sum(grp.map(t=>t.arms[key][2].tested))
    }
    out.work.cold16=sum(grp.map(t=>t.cost.live16.tested))
    out.work.cold32=sum(grp.map(t=>t.cost.live32.tested))
    out.unique=grp.filter(t=>{
      const a=t.arms.live
      return a[3][7][3]===1
    }).length // unique BEFORE purchase 16
    report[['known','relabel','triple','four','cross'][k]]=out
  }
  return {histories:H,edges:series.map(s=>s.mem.edges.length),report}
}

// Reproduce with node order.mjs H or node order.mjs summary H1.json H2.json ...
if(typeof process!=="undefined" && process.argv[2]){
  if(process.argv[2]==="summary"){
    const {readFileSync}=await import("node:fs")
    console.log(JSON.stringify(reduceStudies(process.argv.slice(3).map(f=>JSON.parse(readFileSync(f,"utf8"))))))
  }else{
    console.log(JSON.stringify(study(Number(process.argv[2]))))
  }
}
export {study,graph,run,refit,reduceStudies}
