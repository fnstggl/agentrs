"use strict";
const P=require('./prior.cjs'),R=require('./revision.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
function locate(i,j){
 const {L,D,tasks,tests}=P.scenario(i),h=tests[j],hist=R.histories(i);
 const prior=P.mix(P.practice(L,tasks,951312+17*i,'isolate').path.at(-1),.15);
 const path=P.episode(D,prior,h.start,h.open(),5111132+i*17+j,'spread');
 const X=path.X.concat(h.more),y=path.y.concat(h.extra),Z=P.compile(D,X);
 // Privileged interventions for diagnosis ONLY.
 const random=P.rng(120511+371*i),delta=()=> (.14+.27*random())*(random()<.5?1:-1)*(j===2?-1:1);
 const u=delta(),v=delta(),real=P.move(hist.env.law,u,v),approx=P.move(hist.ops,u,v);
 const g=Math.floor(P.rng(33922421+53*i+j)()*D.G),tree=D.graph[g];
 const pred=(ops=real)=>P.score([{tree,ops}],X,y,h);
 const priv={i,j,g,tree,exact:pred(),exactShift:pred(approx),trueGate:pred(hist.ops.map((o,k)=>({...o,split:real[k].split}))),real:real[1].split,approx:approx[1].split};
 const fixed={...D,G:1,N:D.H,graph:[tree]};
 const one=Z.map(z=>seq(D.H,r=>z[r*D.G+g]));
 const judge=(m,z,t,keep=seq(32),p=prior)=>{
   const s=P.fit(m,keep.map(l=>z[l]),keep.map(l=>y[l]),p);
   const set=P.exportSet(m,s);
   return [P.score(set,X.slice(0,t),y.slice(0,t),h),set.filter(w=>w.tree===tree).length];
 };
 const seqn=[8,9,10,11,12,32];
 return {...priv,live:seqn.map(n=>judge(D,Z,n,seq(n))),fixed:seqn.map(n=>judge(fixed,one,n,seq(n))),
      without:seq(4,k=>judge(D,Z,32,seq(32).filter(n=>n!==k+8))),
      none:judge(D,Z,32,seq(32),P.uniform(81))};
}
module.exports={locate};
if(require.main===module)for(const [i,j] of [[90204,0],[90215,0],[90218,2],[90213,2]])console.log(JSON.stringify(locate(i,j)));
