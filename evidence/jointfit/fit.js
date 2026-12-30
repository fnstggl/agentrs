'use strict'
// Four-command transition graphs. No simulator access except buy(), called
// only after every retained alternative and the candidate lock are committed.
function need(x){if(!x)throw Error('invalid finite forecast')}
function index(i,k){need(Number.isInteger(i)&&i>=0&&i<k);return i}
function states(g,w){
  let s=0,out=[0]
  for(const a of w){s=index(g[s][index(a,4)],g.length);out.push(s)}
  return out
}
function refit(g,tape){
  const count=g.map(()=>[0,0,0,0])
  for(const [w,y] of tape){
    need(w.length+1===y.length)
    states(g,w).forEach((s,i)=>count[s][index(y[i],4)]++)
  }
  return count.map(a=>a.indexOf(Math.max(...a)))
}
function forecast(model,w){
  return states(model.graph,w).map(i=>index(model.labels[i],4))
}
function program(graph,labels){
  return {initial:[0],nodes:[['read',0],['input'],['affine',0,4,0],
    ['combine',2,1],['gather',3,graph.flat()],['write',0,4],['gather',0,labels]],out:6}
}
function conflicts(g,goals,models){
  const visits=goals.map(w=>states(g,w).at(-1))
  const witnesses=[]
  for(const model of models){
    const groups=g.map(()=>[[],[],[],[]])
    goals.forEach((w,i)=>groups[visits[i]][forecast(model,w).at(-1)].push(i))
    let upper=0
    const pairs=[]
    for(const a of groups){
      upper+=Math.max(...a.map(x=>x.length))
      const q=a.map(x=>x.slice())
      while(true){
        q.sort((x,y)=>y.length-x.length)
        if(!q[1].length)break
        pairs.push([q[0].pop(),q[1].pop()])
      }
    }
    witnesses.push({upper,pairs})
  }
  return witnesses
}
// Prefix indices are determined only by the words. For a finite list of
// imagined future questions, two suffixes demanding different replies
// from the SAME possible world require distinct predecessor states.
function requirements(goals,models,words){
  const nodes=[[-1,-1]],child=[[-1,-1,-1,-1]],ends=[]
  function insert(w){
    let s=0
    for(const a of w){
      index(a,4)
      if(child[s][a]===-1){
        child[s][a]=nodes.length;nodes.push([s,a]);child.push([-1,-1,-1,-1])
      }
      s=child[s][a]
    }
    return s
  }
  const signatures=new Map()
  for(const w of goals){
    const i=insert(w)
    ends.push(i)
    signatures.set(i,models.map(m=>forecast(m,w).at(-1)).join(''))
  }
  for(const w of words)insert(w)
  need(nodes.length<=512)
  const differ=nodes.map(()=>new Uint8Array(nodes.length))
  for(let i=nodes.length-1;i>=0;i--)for(let j=i-1;j>=0;j--){
    if((signatures.has(i)&&signatures.has(j)&&signatures.get(i)!==signatures.get(j))||
        child[i].some((v,a)=>v>=0&&child[j][a]>=0&&differ[v][child[j][a]])){
      differ[i][j]=differ[j][i]=1
    }
  }
  return {nodes,ends,differ,distinct:new Set(signatures.values()).size}
}
// Search only paths observed in a common tape, imagined future fit or
// target questions. Missing transitions go to reset. No global optimality
// beyond these words, caps and the stipulated majority refit.
function synthesize(models,past,goals,future,cap,budget=200000){
  need(models.length>0&&goals.length>0&&future.length>0&&cap>=1&&cap<=32&&Number.isInteger(cap))
  need(Number.isSafeInteger(budget)&&budget>0)
  // Enforce exact replay of the prior traces as well as future goal accuracy.
  goals=goals.concat(past.flatMap(([w])=>w.map((_,i)=>w.slice(0,i+1)).concat([[]])))
  const words=past.map(([w])=>w).concat(future.flat())
  const {nodes,ends,differ,distinct}=requirements(goals,models,words)
  const checks=models.map(m=>{
    for(const [w,y] of past)need(Array.isArray(y)&&y.length===w.length+1&&y.every(v=>Number.isInteger(v))&&String(y)===String(forecast(m,w)))
    return {goal:goals.map(w=>forecast(m,w).at(-1)),
            tapes:future.map(cont=>past.concat(cont.map(w=>[w,forecast(m,w)])))}
  })
  let work=0,rejected=0,full=0,censored=false
  const assigned=[0],g=Array.from({length:cap},()=>[-1,-1,-1,-1])
  function visit(i,n,limit){
    if(work>=budget){censored=true;return null}
    work++
    if(i===nodes.length){
      full++
      const graph=g.slice(0,n).map(row=>row.map(v=>Math.max(0,v)))
      for(const {goal,tapes} of checks)for(const tape of tapes){
        const labels=refit(graph,tape)
        if(ends.some((j,k)=>labels[assigned[j]]!==goal[k])){rejected++;return null}
      }
      return graph
    }
    const [p,a]=nodes[i],row=g[assigned[p]],old=row[a]
    for(let s=old<0?0:old;s<=(old<0?Math.min(n,limit-1):old);s++){
      let ok=true
      for(let j=0;j<i;j++)if(differ[i][j]&&assigned[j]===s){ok=false;break}
      if(!ok){rejected++;continue}
      assigned[i]=s;row[a]=s
      const result=visit(i+1,Math.max(s+1,n),limit)
      row[a]=old
      if(result||censored)return result
    }
    return null
  }
  let graph=null
  for(let k=distinct;k<=cap&&!graph&&!censored;k++)graph=visit(1,1,k)
  return {graph,distinct,work,full,rejected,censored}
}
function plan(models,past,goals,offers,cap,budget=200000){
  const trials=[]
  for(const w of [null,...offers]){
    const predictions=w===null?[]:models.map(m=>forecast(m,w))
    const fit=synthesize(models,past,goals,[w===null?[]:[w]],cap,budget)
    trials.push({w,predictions,...fit})
  }
  const good=trials.filter(t=>t.graph).sort((a,b)=>(Number(a.w!==null)-Number(b.w!==null))||
    a.w.length-b.w.length||a.graph.length-b.graph.length||a.work-b.work)
  return {selected:good.length?trials.indexOf(good[0]):-1,trials}
}
function deploy(plan,past,buy){
  if(plan.selected<0)return {declined:true,censored:plan.trials.some(t=>t.censored)}
  const {w,predictions,graph}=plan.trials[plan.selected]
  const lock=JSON.stringify(graph)
  const y=w===null?null:buy(w.slice())
  if(w!==null&&(!Array.isArray(y)||!predictions.some(p=>p.length===y.length&&p.every((v,i)=>y[i]===v))))return {declined:true,contradiction:true,lock,w,y}
  const g=JSON.parse(lock),labels=refit(g,w===null?past:past.concat([[w,y]]))
  return {lock,w,y,program:program(g,labels)}
}
module.exports={states,refit,forecast,program,conflicts,requirements,synthesize,plan,deploy}
