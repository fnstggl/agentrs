'use strict';
const assert=require('node:assert/strict');
const I=require('./inverse.cjs'),V=require('./inverse_fast.cjs'),P=require('./prior.cjs');
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i));
function check(i,shape) {
  const {tasks,L,D,ops,h}=I.env(i,shape);
  const live=I.learn(L,ops,tasks),bank=I.sample(live.law,81821+i),r=V.reader(D,ops,bank);
  assert.equal(live.counter.fits,27648);
  assert.equal(L.length,192);assert.equal(D.length,576);
  assert.equal(tasks[0].X.length,32);
  for(const q of tasks)assert.deepEqual(Object.keys(q),['X','y']);
  const fast=V.dag(D);
  let n=0;
  for(const law of bank){
    const b=V.compile(law);
    for(const x of h.X.slice(0,4)){
      const v=new Float64Array(D.length);V.render(fast,ops,b,x,v,0);
      D.forEach((tree,j)=>{assert.equal(v[j],I.execute(tree,x,ops,law));n++});
    }
    for(const z of [-5,-3.821,-.007,.201,2.223,4,8]){
      const d=I.boundary(law,z);
      for(const delta of [-1e-10,0,1e-10,-.5,.5])assert.equal(V.right(d+delta,z,b),d+delta>d);
    }
  }
  let previous;
  for(const k of [8,12,32]){
    const X=h.X.slice(0,k),y=h.y.slice(0,k);
    const a=r(X,y),b=I.read(D,ops,bank,X,y);
    assert.deepEqual(a,b);
    assert.equal(a.length,16);
    const serial=JSON.parse(JSON.stringify(a));
    // Reconstruct refits independently via the uncentered two by two normal equations.
    const pred=h.query.map(()=>0);
    for(const one of serial){
      const f=x=>I.execute(one.tree,x,one.ops,one.law);
      const u=X.map(f),sum=v=>v.reduce((s,q)=>s+q,0);
      const ux=sum(u),uy=sum(y),a2=.03+sum(u.map(v=>v*v)),u2=sum(u.map((v,j)=>v*y[j]));
      const det=k*a2-ux*ux;
      const slope=(k*u2-ux*uy)/det,bias=(a2*uy-ux*u2)/det;
      h.query.forEach((x,j)=>pred[j]+=(slope*f(x)+bias)/16);
    }
    const err=P.avg(pred.map((v,j)=>(v-h.truth[j])**2));
    assert.ok(Math.abs(err-I.score(a,X,y,h))<1e-10);
    previous=a;
  }
  assert.throws(()=>r(h.X.slice(0,8),h.y.slice(0,8)),/continuation/);
  const changed=structuredClone(h.X);changed[0][1]+=.1;
  assert.throws(()=>r(changed,h.y),/changed prefix/);
  assert.deepEqual(r(h.X,h.y),previous);
  return {i,shape,n};
}
function fixture(){
  // When internal sign changes, the output of its parent must change too.
  const c=v=>[v,0,0,0,0,0,0,0,0,0],ops=[{left:[1,3,...c(0).slice(2)]},{left:c(-1),right:c(1),split:[1,0,0]}];
  const tree=[0,[1,0,1],2],x=[.15,.4,-.3,0];
  const alts=I.options(tree,x,ops);
  assert.deepEqual(alts.map(q=>q.v),[-2,4]);
  assert.equal(I.execute(tree,x,ops,{centers:[],w:[1,0,0]}),-2);
  assert.equal(I.execute(tree,x,ops,{centers:[],w:[0,0,0]}),4);
  const cuts=seq(75,j=>({d:(j-37)/40,z:0,weight:1,sign:j>48?1:-1}));
  const f=I.construct(cuts),g=I.construct(cuts.map(c=>({...c,d:-c.d,sign:-c.sign})));
  assert.ok(I.boundary(f,0)>.2 && I.boundary(g,0)<-.2);
  assert.deepEqual(I.sample(f,2),I.sample(f,2));
}
fixture();
for(const [i,shape] of [[93504,'bend'],[93511,'ripple'],[93503,'straight']])console.log(check(i,shape));
