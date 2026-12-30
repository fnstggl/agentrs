'use strict'
const {random,shuffle,range,head,sum,setup,leaf}=require('./editor')
const {problem,accuracy}=require('./practice')
const {grow,live,rebuild}=require('./active')
const {conventional}=require('./rivals')
const {compile}=require('./deploy')
function measure(data,v,seed,side){
  const {X,labels,Z,q,pool,hold}=problem(data,seed,'validate',side)
  const key=seed+571
  const next=shuffle(range(X.length).slice(8),random(571+key))
  const run=(rule,buyer)=>{
    const got=new Set()
    const pay=i=>{
      if(got.has(i)||got.size>=32)throw Error('duplicate or exceeded')
      got.add(i)
      return labels[i]
    }
    const a=live(X,pay,v,key,rule,buyer)
    const t=a.paid.concat(next.filter(i=>!got.has(i)).slice(0,16).map(i=>[i,pay(i)]))
    if(got.size!==32)throw Error('count')
    return {a,t}
  }
  const {a,t}=run('learn','active')
  const {a:cover,t:ct}=run('learn','cover')
  const {a:plain,t:pt}=run('learn','plain')
  const arms={},charges={},locks={}
  const record=(name,g,paid=t)=>{
    const raw=compile(g.t)
    if(raw.nodes.length>256||raw.nodes.reduce((s,v)=>s+1+(v[0]==='gather'?v[2].length:0),0)>65536)throw Error('D01 cap')
    locks[name]=g.t
    charges[name]=g.cost
    arms[name]=[16,32].map(n=>accuracy(head(g.t,X,paid.slice(0,n)),Z,q))
  }
  record('live',a)
  record('coverage',cover,ct)
  record('passive',plain,pt)
  record('fixed8',{t:a.states[0]})
  record('constant',{t:{}})
  const near=t.slice(0,16)
  for(const [name,rule,m,rev] of [['restart','learn',10,false],['broad','learn',16,false],['reverse','learn',10,true],
      ['greedy','greedy',10,false],['density','density',10,false],['random','random',10,false]]){
    record(name,rebuild(X,near,v,key,rule,m,rev))
  }
  // Erase from 12, keep the post-12 trajectory schedule.
  const E=setup(X),r=random(key)
  const g=grow(E,{},t.slice(0,12),v,r,'learn',10,5)
  record('erase', {...grow(E,g.t,near,v,r,'learn',10,2),cost:E.cost})
  for(const rule of ['learn','greedy']){
    const b=rebuild(X,t,v,key,rule)
    const name='fresh32_'+rule
    locks[name]=b.t
    charges[name]=b.cost
    arms[name]=[null,accuracy(head(b.t,X,t),Z,q)]
  }
  for(const [s,paid] of [['',t],['Cover',ct]]){
    for(const n of [16,32]){
      const pred=conventional(X,paid.slice(0,n),Z)
      for(const [name,z] of Object.entries(pred)){
        const a=name+s
        if(!arms[a])arms[a]=[]
        arms[a].push(sum(z.map((p,i)=>+(p===q[i]))))
      }
    }
  }
  return {seed,side,arms,charges,locks,t,ct,pt,log:a.log,steps:a.steps,initial:a.states[0],root:accuracy(head(a.states[0],X,t.slice(0,8)),Z,q),test:q.length}
}
function totals(rows){
  const o={}
  for(const name of Object.keys(rows[0].arms))o[name]=[0,1].map(i=>rows.some(x=>x.arms[name][i]===null)?null:sum(rows.map(x=>x.arms[name][i])))
  return {test:sum(rows.map(x=>x.test)),root:sum(rows.map(x=>x.root)),o}
}
module.exports={measure,totals}
