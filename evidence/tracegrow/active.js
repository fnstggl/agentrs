'use strict'
const {argmax,random,candidates,edit,leaf,setup,sum}=require('./editor')
const {predict}=require('./value')
function choose(P,t,paid,model,r,rule,m){
  const opts=candidates(P,t,paid,r,m)
  const value=opts.map(a=>rule==='learn'?predict(a.feat,model):rule==='greedy'?a.score:rule==='density'?
    a.feat[0]*(a.feat[7]-.18*a.feat[8]):r())
  const idx=value.map((_,i)=>i).sort((i,j)=>value[j]-value[i])
  return {opts,value,idx}
}
function grow(P,t,paid,model,r,rule,m,count){
  const steps=[]
  for(let j=0;j<count;j++){
    const {opts,value,idx}=choose(P,t,paid,model,r,rule,m)
    if(!idx.length||value[idx[0]]<=0)break
    const a=opts[idx[0]]
    steps.push([paid.length,opts.length,a.k,value[idx[0]]])
    t=edit(t,a)
  }
  return {t,steps}
}
function acquire(P,t,paid,model,r,rule,m,buyer){
  const {opts,idx}=choose(P,t,paid,model,r,rule,m)
  const hypotheses=[t,...idx.slice(0,12).map(i=>edit(t,opts[i]))]
  const predictions=hypotheses.map(tree=>{
    const stats={}
    for(const [i,y] of paid){
      const k=leaf(tree,P.X[i])
      if(!stats[k])stats[k]=[.5,1]
      stats[k][0]+=y;stats[k][1]++
    }
    return P.X.map(x=>{const v=stats[leaf(tree,x)];return v?v[0]/v[1]:.5})
  })
  const rows=[]
  const taken=new Set(paid.map(v=>v[0]))
  for(let j=0;j<4;j++){
    const val=P.I.map(i=>{
      if(taken.has(i))return -Infinity
      let p=0,sq=0
      for(const h of predictions){p+=h[i];sq+=h[i]**2}
      p/=hypotheses.length
      const variance=Math.max(0,sq/hypotheses.length-p*p)
      const density=1/(1+P.D[i][P.nn[i][3]]/P.h)
      const distance=Math.min(...Array.from(taken,u=>P.D[i][u]))/P.h
      const coverage=density*Math.sqrt(distance)
      return buyer==='cover'?coverage:buyer==='plain'?-i:coverage*(.05+p*(1-p)+3*variance)
    })
    const i=argmax(val)
    rows.push({i,p:predictions.map(h=>h[i]),value:val[i]})
    taken.add(i)
  }
  return rows
}
// Only this interface may reveal a label. Each batch locks before its first answer.
function live(X,query,model,seed,rule='learn',buyer='active'){
  const P=setup(X),paid=[],log=[],steps=[],r=random(seed),states=[]
  let t={}
  for(let i=0;i<8;i++)paid.push([i,query(i)])
  for(const count of [3,2,2]){
    const g=grow(P,t,paid,model,r,rule,10,count)
    t=g.t
    states.push(t)
    steps.push(...g.steps)
    if(paid.length===16)break
    const forecasts=acquire(P,t,paid,model,r,rule,10,buyer)
    log.push(forecasts)
    for(const {i} of forecasts)paid.push([i,query(i)])
  }
  return {t,log,paid,steps,states,cost:P.cost}
}
function rebuild(X,paid,model,seed,rule='learn',width=10,reversed=false){
  const P=setup(X)
  const g=grow(P,{},reversed?paid.slice().reverse():paid,model,random(seed),rule,width,7)
  return {...g,cost:P.cost}
}
module.exports={choose,grow,acquire,live,rebuild}
