'use strict'
const {problem}=require('./practice')
const {sum,setup,range,leaf,head,shuffle,random,dist}=require('./editor')
const {compile,execute,fresh}=require('./deploy')
function insist(ok){if(!ok)throw Error('verification mismatch')}
// One label-blind partition control: 7 farthest seeds, 16 centroid rounds.
function cluster(X,Z,paid){
  const centers=[X[0]]
  for(let j=1;j<7;j++){
    let best=-1,row
    for(const x of X){
      const d=Math.min(...centers.map(c=>dist(c,x)))
      if(d>best){best=d;row=x}
    }
    centers.push(row)
  }
  function slot(x){
    const d=centers.map(c=>dist(c,x))
    return d.indexOf(Math.min(...d))
  }
  for(let j=0;j<16;j++){
    const a=X.map(slot)
    for(let k=0;k<7;k++){
      const b=X.filter((x,i)=>a[i]===k)
      if(b.length)centers[k]=range(64).map(i=>sum(b.map(x=>x[i]))/b.length)
    }
  }
  const fit=range(7).map(()=>0)
  for(const [i,y] of paid)fit[slot(X[i])]+=2*y-1
  return Z.map(x=>+(fit[slot(x)]>0))
}
function audit(data,r,mate){
  const {X,labels,Z,q,pool,hold}=problem(data,r.seed,'validate',r.side)
  insist(!hold.some(i=>pool.includes(i)))
  insist(JSON.stringify(mate.initial)===JSON.stringify(r.initial))
  insist(JSON.stringify(mate.log[0])===JSON.stringify(r.log[0]))
  for(const p of [r.t,r.ct,r.pt]){
    insist(p.length===32&&new Set(p.map(v=>v[0])).size===32&&p.every(([i,y])=>labels[i]===y))
  }
  const a=Object.values(r.log).flat()
  insist(a.every(({i,p},j)=>i===r.t[j+8][0]&&p.every(u=>u>0&&u<1)))
  const changed=a.filter(x=>Math.max(...x.p)-Math.min(...x.p)>1e-9).length
  const table={}
  for(let i=0;i<q.length;i++){
    const k=leaf(r.locks.live,Z[i]);table[k]??=[0,0];table[k][q[i]]++
  }
  const upper=sum(Object.values(table).map(t=>Math.max(...t)))
  const o={upper,changed,vm:[],cluster:[],oracle:table}
  for(const n of [16,32]){
    const paid=r.t.slice(0,n),records=paid.map(([i,y])=>[X[i],y])
    const score=p=>sum(p.map((y,i)=>+(y===q[i])))
    o.cluster.push(score(cluster(X,Z,paid)))
    const t=r.locks.live
    const programs=[compile(t),compile(t,'',false),compile(t,null,true),compile(t)]
    const got=programs.map(p=>fresh(p,records,Z))
    const reference=Z.map(head(t,X,paid))
    for(const j of [0,2,3])insist(got[j].every((y,i)=>y===reference[i]))
    insist(score(got[0])===r.arms.live[n/16-1])
    o.vm.push(got.map(score))
  }
  return o
}
module.exports={cluster,audit}
