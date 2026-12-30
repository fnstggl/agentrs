'use strict'
const {random,shuffle,range,setup,argmax,candidates,edit,head,sum}=require('./editor')
function problem(data,seed,phase,side=0){
  if(!['train','validate','new'].includes(phase))throw Error('phase')
  const r=random(seed),names=shuffle(range(5),r).map(i=>i+(phase==='new'?5:0))
  const m={train:15,validate:7,new:20}[phase],n={train:60,validate:30,new:100}[phase]
  const ids=names.map(c=>{
    let a=shuffle(range(data.length).filter(i=>data[i][64]===c),random(902+c))
    if(phase==='train')a=a.slice(0,110)
    if(phase==='validate')a=a.slice(110)
    if(a.length<m+n)throw Error('rows')
    return shuffle(a,r)
  })
  const common=shuffle(ids.flatMap((a,j)=>a.slice(0,[3,3,2,0,0][j])),r)
  const pool=common.concat(shuffle(ids.flatMap(a=>a.slice(0,m)).filter(i=>!common.includes(i)),r))
  const hold=ids.flatMap(a=>a.slice(m,m+n))
  const mask=[0,1,r(2),side,1-side]
  const y=i=>mask[names.indexOf(data[i][64])],x=i=>data[i].slice(0,64)
  return {X:pool.map(x),labels:pool.map(y),Z:hold.map(x),q:hold.map(y),pool,hold}
}
function accuracy(f,Z,q){let a=0;for(let i=0;i<q.length;i++)a+=Number(f(Z[i])===q[i]);return a}
function after(P,t,paid,Z,q,seed){
  const a=candidates(P,t,paid,random(seed),5)
  if(a.length){
    const b=a[argmax(a.map(v=>v.score))]
    if(b.score>0)t=edit(t,b)
  }
  return accuracy(head(t,P.X,paid),Z,q)
}
function lesson(data,seed,phase){
  const r=random(seed+552),{X,labels,Z,q}=problem(data,seed,phase,r(2)),P=setup(X)
  const ids=range(8).concat(shuffle(P.I.slice(8),r)),n=8+2*r(5)
  const tape=ids.slice(0,n+4).map(i=>[i,labels[i]]),paid=tape.slice(0,n)
  let t={}
  for(let d=r(4);d>0;d--){
    const a=candidates(P,t,paid,r,7)
    if(!a.length)break
    t=edit(t,a[r()<.7?argmax(a.map(o=>o.score)):r(a.length)])
  }
  const opts=candidates(P,t,paid,r,10),common=seed+990000
  const base=after(P,t,tape,Z,q,common)
  const picks=shuffle(range(opts.length),r).slice(0,8)
  if(opts.length)picks.push(argmax(opts.map(a=>a.score)))
  const rows=Array.from(new Set(picks),i=>{
    const a=opts[i],correct=after(P,edit(t,a),tape,Z,q,common)
    return [a.feat,a.score,correct-base]
  })
  return {seed,n,base,trials:q.length,rows,cost:P.cost}
}
module.exports={problem,accuracy,after,lesson}
