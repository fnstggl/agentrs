"use strict";
// Post hoc privileged diagnostic. Only call on the bend condition.
// Hold the fitted coefficients fixed and supply successively the exact
// wiring and the exact quadratic gate. Nothing returns to the learner.
const C=require('./carry.cjs'),R=require('./revision.cjs'),B=require('./bend.cjs'),P=require('./prior.cjs'),F=require('./focus.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
function trace(i){
  const a=R.histories(i),L=P.language(a.ops,3),D=P.language(a.ops,4);
  const r=P.rng(56131+13*i),shift=()=> (.14+.27*r())*(r()<.5?1:-1);
  const ops=P.move(a.env.law,shift(),shift()),delta=(.25+.25*r())*(r()<.5?-1:1);
  const bank=C.family(D,21819+31*i);
  const tasks=seq(4,k=>C.host(6617100+17*i+k,L,ops,'bend',delta));
  const {p}=C.train(L,bank,tasks);
  const seed=881733+23*i,h=C.host(seed,D,ops,'bend',delta);
  const uses=t=>typeof t!=='number'&&(t[0]===1||uses(t[1])||uses(t[2]));
  const list=D.graph.filter(uses),tree=list[Math.floor(P.rng(seed)()*list.length)];
  const [u,v,c]=ops[1].split;
  const split=[u,v,c-delta/3,delta*v*v,-2*delta*v*u,delta*u*u];
  const replace=pair=>[pair[0],{...pair[1],split}];
  const actual=replace(ops),gate=replace(a.ops);
  const rows=[8,12,32].map(n=>{
    const X=h.X.slice(0,n),y=h.y.slice(0,n);
    const ids=F.screen(D,P.compile(D,X),y).top;
    const M={bank,H:bank.length,G:1,N:bank.length,graph:[tree]};
    const Z=X.map(x=>Float64Array.from(bank,o=>B.compute(tree,o,x)));
    const correct=P.exportSet(M,P.fit(M,Z,y,p));
    const live=C.evaluate(D,bank,h,n,{live:p}).live[0];
    const score=ops=>B.grade([{tree,ops}],X,y,h);
    return {n,live,rank:ids.indexOf(D.graph.indexOf(tree)),correct:B.grade(correct,X,y,h),gate:score(gate),full:score(actual)};
  });
  return {i,tree,rows};
}
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(trace(+i)));
