"use strict";
// Post hoc search over additional terms in the learned operation.
// Uses only the decision data, frozen coarse shortlist and practice belief.
const A=require('./aim.cjs'),F=require('./focus.cjs'),P=require('./prior.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
function compute(t,ops,x){
  if(typeof t==='number')return x[t];
  const a=compute(t[1],ops,x),b=compute(t[2],ops,x),p=ops[t[0]],s=p.split;
  const c=s&&a*s[0]+b*s[1]>s[2]+(s.length>3?s[3]*a*a+s[4]*a*b+s[5]*b*b:0)?p.right:p.left;
  return c[0]+a*(c[1]+b*c[3]+a*(c[4]+b*c[6]+a*c[8]))+b*(c[2]+b*(c[5]+a*c[7]+b*c[9]));
}
function expand(D,p,seed,curved){
  const r=P.rng(seed),{bank,p:w}=F.grid(D,p,true);
  const extra=bank.map(o=>{
    const a=P.move(o,(r()-.5)*.0275,(r()-.5)*.0275);
    const q=seq(3,()=>.9*(r()-.5));
    return a.map(t=>curved&&t.split?{...t,split:t.split.concat(q)}:t);
  });
  return {bank:bank.concat(extra),prior:Float64Array.from([...w,...w],v=>v/2)};
}
function choose(D,p,X,y,seed){
  const ids=F.screen(D,P.compile(D,X),y).top;
  const tree=ids.map(g=>D.graph[g]);
  const {bank,p:w}=F.grid(D,p,true);
  const M={bank,graph:tree,G:16,H:bank.length,N:16*bank.length};
  const Z=P.compile(M,X);
  const sets={standard:P.exportSet(M,P.fit(M,Z,y,w))};
  for(const kind of ['linear','quadratic']){
    const {bank,prior}=expand(D,p,seed,kind==='quadratic');
    const N=16*bank.length,m={...M,bank,N,H:bank.length};
    const V=X.map((x,k)=>{
      const z=new Float64Array(N);z.set(Z[k]);
      for(let j=M.N;j<N;j++)z[j]=compute(tree[j%16],bank[Math.floor(j/16)],x);
      return z;
    });
    sets[kind]=P.exportSet(m,P.fit(m,V,y,prior));
  }
  return sets;
}
// Independent fresh readout. Grading labels are not accessible to choose().
function grade(set,X,y,h){
  const pred=new Float64Array(h.query.length);
  for(const {tree,ops} of set){
    const z=X.map(x=>compute(tree,ops,x));
    const u=P.avg(z),v=P.avg(y);
    let num=0,den=.03;
    for(let k=0;k<z.length;k++){num+=(z[k]-u)*(y[k]-v);den+=(z[k]-u)**2}
    for(let k=0;k<pred.length;k++)pred[k]+=(v+num/den*(compute(tree,ops,h.query[k])-u))/set.length;
  }
  return P.avg(h.truth.map((v,k)=>(v-pred[k])**2));
}
function run(d){
  const t=Date.now(),{i}=d,{D,p}=F.priorState(i,d.trace);
  const rows=d.tests.map((v,j)=>{
    const h=A.host(i,D,!!j),q=v.project;
    const X=h.X.concat(q.trace.map(a=>a.x),h.more),y=h.y.concat(q.trace.map(a=>a.reply),h.extra);
    return [12,32].map(n=>{
      const xx=X.slice(0,n),yy=y.slice(0,n);
      const sets=choose(D,p,xx,yy,3550+i);
      const score=Object.fromEntries(Object.entries(sets).map(([k,set])=>[k,grade(set,xx,yy,h)]));
      if(Math.abs(score.standard-q[n===12?'twelve':'end'])>1e-9)throw Error('refit');
      const has=t=>typeof t!=='number'&&(t[0]===1||has(t[1])||has(t[2]));
      score.curved=sets.quadratic.filter(z=>has(z.tree)&&z.ops[1].split?.length>3).length;
      return score;
    });
  });
  return {i,rows,ms:Date.now()-t};
}
module.exports={compute,choose,grade,run};
if(require.main===module)for(const file of process.argv.slice(2))
  for(const s of require('node:fs').readFileSync(file,'utf8').trim().split('\n'))console.log(JSON.stringify(run(JSON.parse(s))));
