'use strict';
// Use noisy binary comparisons to estimate a switching surface. Maintain
// uncertainty over coefficients in the local coordinate system of the split.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),R=require('./revision.cjs');
const {ar}=T;
const dims=6,zero=()=>ar(dims,()=>0);
const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
function phi(z){
  z=Math.max(-1.06,Math.min(1.06,z));
  const w=[1,z];
  while(w.length<dims)w.push(2*z*w[w.length-1]-w[w.length-2]);
  return w;
}
function side([u,v,h],m,x,y){return u*x+v*y>h+dot(m,phi(v*x-u*y))}
function apply(p,x,y){
  const c=p.m&&side(p.split,p.m,x,y)?p.right:p.left;
  if(!p.m)return P.run([0,0,1],[p],[x,y]);
  return c[0]+x*(c[1]+y*c[3]+x*(c[4]+y*c[6]+x*c[8]))+y*(c[2]+y*(c[5]+x*c[7]+y*c[9]));
}
function fit(rows,q,m){
  const surfaces=[0,1].map((branch)=>{
    const d=(branch?q.right:q.left).findLastIndex(x=>x!==0)+1;
    const A=ar(d,i=>ar(d+1,j=>i===j ? .003 : 0));
    for(const [x,y,z] of rows){
      if(Number(side(q.split,m,x,y))!==branch)continue;
      const t=[1,x,y,x*y,x*x,y*y,x*x*y,x*y*y,x*x*x,y*y*y];
      for(let i=0;i<d;i++)for(let j=0;j<=d;j++)A[i][j]+=t[i]*(j===d?z:t[j]);
    }
    for(let i=0;i<d;i++){
      const denom=A[i][i];
      for(let k=i;k<=d;k++)A[i][k]/=denom;
      for(let j=0;j<d;j++)if(i!==j){
        const factor=A[j][i];
        for(let k=i;k<=d;k++)A[j][k]-=factor*A[i][k];
      }
    }
    return A.map(v=>v[d]).concat(Array(10-d).fill(0));
  });
  return {left:surfaces[0],right:surfaces[1],split:q.split,m};
}

function standard(n=dims){
  const scale=[.125,.16,.12,.07,.04,.022];
  return ar(dims,i=>ar(dims,j=>i===j&&i<n?scale[i]**2:0));
}
function train(histories){
  const records=histories.filter(v=>v.m!==null);
  return standard().map((r,j)=>r.map((v,k)=>.12*v+.88*P.avg(records.map(a=>a.m[j]*a.m[k]+a.C[j][k]))));
}
function estimate(first,p,buy,prior,forced=null){
  const [u,v,h]=p.split;
  let m=zero(),C=prior.map(r=>r.slice());
  const queries=[],rows=first.slice();
  const left={left:p.left},right={left:p.right};
  const vals=([x,y])=>[apply(left,x,y),apply(right,x,y)];
  function step([x,y],yhat){
    const [a,b]=vals([x,y]);
    const err=Math.min(Math.abs(yhat-a),Math.abs(yhat-b));
    const trust=Math.min(1,Math.abs(a-b)/.22)*Math.min(1,.15/(err+.001));
    if(trust<.25)return;
    const f=phi(v*x-u*y),proj=C.map(r=>dot(r,f));
    const variance=dot(f,proj)+.0015**2;
    const sd=Math.sqrt(variance);
    const sign=Math.abs(yhat-a)>Math.abs(yhat-b)?1:-1;
    const z=sign*(u*x+v*y-h-dot(f,m))/sd;
    if(z>4)return;
    // Normal moments conditional on a noisy half-space observation.
    const t=Math.max(-3,Math.min(z,4)),q=1/(1+.2316419*Math.abs(t));
    const density=Math.exp(-t*t/2)/Math.sqrt(2*Math.PI);
    const tail=density*q*(.31938153+q*(-.356563782+q*(1.781477937+q*(-1.821255978+q*1.330274429))));
    const ratio=density/(t>0?1-tail:tail);
    const weight=trust*(z < -3 ? .1 : 1);
    m=m.map((a,j)=>a-sign*proj[j]*ratio*weight/sd);
    C=C.map((r,j)=>r.map((x,k)=>x-weight*ratio*(ratio+t)*proj[j]*proj[k]/variance));
  }
  for(const [x,y,z] of first)step([x,y],z);
  for(let t=0;t<32;t++){
    let best=-1,point;
    for(let j=-40;j<=40;j++){
      const z=j/40,f=phi(z),d=h+dot(m,f),x=[u*d+v*z,v*d-u*z];
      if(x.some(v=>Math.abs(v)>1))continue;
      const [a,b]=vals(x),weight=Math.min(1,Math.abs(a-b)/.35);
      const variance=dot(f,C.map(r=>dot(r,f)));
      const merit=variance*weight**2;
      if(merit>best){best=merit;point=x}
    }
    const x=forced?forced[t]:(point||[0,0]);
    const pred=vals(x),y=buy(x);
    queries.push({x,pred,y});rows.push([...x,y]);step(x,y);
  }
  return {model:fit(rows,p,m),m,C,queries};
}
module.exports={phi,apply,estimate,train,standard,fit};
