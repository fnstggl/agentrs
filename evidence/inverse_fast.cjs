"use strict";
// Fast exact forward pass. For each sampled law, bound the residual between
// adjacent tabulation points. Resolve close calls with the exact expression.
const I=require('./inverse.cjs'),P=require('./prior.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
function compile(law){
  const {w,centers}=law;
  const values=Float64Array.from(seq(257,j=>I.boundary(law,(j-128)/32)));
  // Interpolation error <= max |f''| h^2/8. Gaussian bumps have
  // max absolute second derivative 1/sigma^2 before scaling.
  const err=(.44*Math.abs(w[2])+w.slice(3).reduce((s,v)=>s+Math.abs(v)*.16/.29**2,0))/(8*32**2)+1e-10;
  return {values,err,law};
}
function right(d,z,b){
  const j=z*32+128,k=Math.floor(j);
  if(k>=0&&k<256){
    const w=b.values,e=d-(w[k]+(j-k)*(w[k+1]-w[k]));
    if(Math.abs(e)>b.err)return e>0;
  }
  return d>I.boundary(b.law,z);
}
// Share nodes across candidate trees at a given input and operation.
function dag(graph){
  const ids=new Map(),left=[],right=[],op=[];
  function node(t){
    if(typeof t==='number')return t;
    const k=JSON.stringify(t);
    if(ids.has(k))return ids.get(k);
    const a=node(t[1]),b=node(t[2]),j=op.length;
    left.push(a);right.push(b);op.push(t[0]);ids.set(k,j+4);return j+4;
  }
  return {roots:graph.map(node),left,right,op};
}
function render(d,ops,law,x,z,offset){
  const buf=new Float64Array(4+d.op.length);buf.set(x);
  for(let j=0;j<d.op.length;j++){
    const a=buf[d.left[j]],b=buf[d.right[j]],p=ops[d.op[j]],s=p.split;
    const c=s&&right(s[0]*a+s[1]*b-s[2],s[1]*a-s[0]*b,law)?p.right:p.left;
    buf[j+4]=c[0]+a*(c[1]+b*c[3]+a*(c[4]+b*c[6]+a*c[8]))+b*(c[2]+b*(c[5]+a*c[7]+b*c[9]));
  }
  for(let j=0;j<d.roots.length;j++)z[offset+j]=buf[d.roots[j]];
}
function reader(graph,ops,laws){
  const G=graph.length,H=laws.length,m={G,H,N:G*H,graph,bank:laws};
  const d=dag(graph),bank=laws.map(compile),Z=[],seen=[];
  return (X,y)=>{
    if(X.length!==y.length||X.length<seen.length)throw Error('invalid continuation');
    for(let j=0;j<seen.length;j++)if(X[j].some((v,k)=>v!==seen[j][k]))throw Error('changed prefix');
    for(let i=Z.length;i<y.length;i++){
      const z=new Float64Array(m.N);
      for(let j=0;j<H;j++)render(d,ops,bank[j],X[i],z,j*G);
      Z.push(z);seen.push(X[i].slice());
    }
    const s=P.fit(m,Z,y,P.uniform(H));
    return P.draws(m,s,16).map(v=>({tree:v.tree,ops,law:v.ops}));
  };
}
module.exports={compile,right,dag,render,reader};
