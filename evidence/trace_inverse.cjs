'use strict';
// Retrospective diagnostic only. Oracle interventions are isolated here.
const I=require('./inverse.cjs'),V=require('./inverse_fast.cjs'),R=require('./revision.cjs'),P=require('./prior.cjs'),U=require('./uncertain.cjs');
function replay(i,shape){
  const {D,L,tasks,h,ops}=I.env(i,shape),a=R.histories(i);
  const uses=t=>typeof t!=='number'&&(t[0]===1||uses(t[1])||uses(t[2]));
  const list=D.filter(uses),tree=list[Math.floor(P.rng(881733+23*i)()*list.length)];
  const improved=ops.map((p,j)=>U.refine(p,a.env.practice[j]));
  const exact=ops.map((p,j)=>({...p,left:a.env.law[j].left,right:a.env.law[j].right}));
  const X=h.X.slice(0,12),y=h.y.slice(0,12),test=b=>I.score(b,X,y,h);
  function arm(q){
    const {law,trace}=I.learn(L,q,tasks),bank=I.sample(law,81821+i);
    const art=V.reader(D,q,bank)(X,y),forced=V.reader([tree],q,bank)(X,y);
    const fixed=art.map(v=>({...v,tree}));
    return {actual:test(art),forceGraph:test(fixed),reinfer:test(forced),right:art.filter(v=>v.tree===tree).length,practice:trace[2].loss};
  }
  const wrong=ops.map((p,j)=>p.split?a.env.practice[j].filter(([x,y])=>{
    const sign=([a,b,h])=>x*a+y*b>h;
    return sign(p.split)!==sign(a.env.law[j].split);
  }).length:0);
  return {i,shape,graph:D.indexOf(tree),wrong,original:arm(ops),oracle:arm(exact),refined:arm(improved)};
}
for(const [i,shape] of [[94612,'ripple'],[94612,'straight'],[94604,'bend']])console.log(JSON.stringify(replay(i,shape)));
