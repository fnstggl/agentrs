'use strict'
const {lesson}=require('./practice')
const {fit,evaluate}=require('./value')
function train(data,phase,prior){
  const start=phase==='train'?70201:81201,n=phase==='train'?480:120
  const ds=[]
  for(let seed=start;seed<start+n;seed++)ds.push(lesson(data,seed,phase))
  const v=phase==='train'?fit(ds):prior
  const stats=evaluate(ds,v)
  const counts=ds.map(d=>[d.seed,d.n,d.base,d.rows.map(a=>a[2])])
  return {v,counts,stats}
}
module.exports={train}
