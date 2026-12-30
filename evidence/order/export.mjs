// Produce only frozen programs, with no solver state, in the Python VM format.
import {readFileSync} from 'node:fs'
import {graph} from './order.mjs'
import {graph as design} from './design.mjs'
for(const path of process.argv.slice(2)){
  const s=JSON.parse(readFileSync(path,'utf8'))
  for(const t of s.tasks){
    for(const n of [16,32])for(const [name,a] of Object.entries(t.scores[n])){
      const g=(s.h<87200?graph:design)(a.p)
      g.nodes[g.out][2]=a.head
      console.log(JSON.stringify([s.h,t.k,t.twin,n,name,g]))
    }
  }
}
