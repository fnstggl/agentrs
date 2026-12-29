"use strict";
const F=require('./focus.cjs'),P=require('./prior.cjs');
const fs=require('node:fs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
// Integrate over gates while preserving the exact count of every graph
// in a specified committee. Common conditional quantiles on both grids.
function crossed(D,p,X,y,h,trees){
  const ids=[...new Set(trees.coarse.concat(trees.standard))];
  const results={};
  let cost=0;
  for(const level of ['coarse','fine']){
    const {bank,p:mass}=level==='fine'?F.grid(D,p,true):{bank:D.bank,p};
    const t={G:ids.length,H:bank.length,N:ids.length*bank.length,bank,graph:ids.map(i=>D.graph[i])};
    const Z=P.compile(t,X);
    cost+=t.N;
    const byTree=new Map();
    for(const [g,id] of ids.entries()){
      const one={G:1,H:t.H,N:t.H,graph:[D.graph[id]],bank};
      const values=Z.map(z=>Float64Array.from(seq(t.H,j=>z[j*t.G+g])));
      byTree.set(id,P.fit(one,values,y,mass));
    }
    for(const k of ['coarse','standard']){
      const set=[];
      for(const [g,id] of ids.entries()){
        const n=trees[k].filter(i=>i===id).length;
        if(!n)continue;
        const one={G:1,H:t.H,N:t.H,graph:[D.graph[id]],bank};
        for(const {tree,ops} of P.draws(one,byTree.get(id),n))set.push({tree,ops});
      }
      if(set.length!==16)throw Error('counts');
      results[k+'_'+level]=P.score(set,X,y,h);
    }
  }
  return {cost,results,changed:JSON.stringify(trees.coarse.slice().sort())!==JSON.stringify(trees.standard.slice().sort())};
}
function verify(d){
  const t=Date.now(),{D,p,tests}=F.priorState(d.i,d.trace);
  let common=0;
  const rows=d.rows.map(({j,trace,scores})=>{
    const h=tests[j],host=h.open();
    const answers=trace.map(q=>host(q.x));
    if(answers.some((v,i)=>v!==trace[i].reply))throw Error('answer');
    const X=h.start.X.concat(trace.map(q=>q.x),h.more),y=h.start.y.concat(answers,h.extra);
    const {trees,loss}=scores[1];
    // Alternate implementation with no reuse of the screening statistic
    // for final deployment. Check both primary contrasts numerically.
    for(const k of ['standard','global','coarse']){
      const fine=k==='standard';
      const ids=fine?scores[1].top:seq(D.G);
      const {bank,p:mass}=k==='coarse'?{bank:D.bank,p}:F.grid(D,p,fine);
      const m={bank,graph:ids.map(i=>D.graph[i]),G:ids.length,H:bank.length,N:bank.length*ids.length};
      common+=m.N;
      const Q=P.fit(m,P.compile(m,X),y,mass);
      const set=P.exportSet(m,Q);
      if(set.some((s,l)=>D.graph.indexOf(s.tree)!==trees[k][l]))throw Error(k+' wiring');
      if(Math.abs(P.score(set,X,y,h)-loss[k])>1e-10)throw Error(k+' score');
    }
    return crossed(D,p,X,y,h,trees);
  });
  return {i:d.i,rows,common,ms:Date.now()-t};
}
module.exports={verify,crossed};
if(require.main===module)for(const file of process.argv.slice(2))
  for(const s of fs.readFileSync(file,'utf8').trim().split('\n'))console.log(JSON.stringify(verify(JSON.parse(s))));
