'use strict';
// Joint inference of a computation, an affine readout and which measurement
// (if any) was unreliable. Compute every mask before drawing any programs.
const P=require('./prior.cjs'),T=require('./temporal.cjs'),D=require('./moment_trial.cjs');
const {ar}=T,graph=P.language([],4).graph,G=graph.length,N=G*81;
const delay=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));
const tree=j=>T.bind(graph[j%G],delay[Math.floor(j/G)]);
function value(t,ops,x){
  return typeof t==='number'?x[t]:D.evalNode(ops[t[0]],value(t[1],ops,x),value(t[2],ops,x));
}
function gamma2(k){
  if(k<1)throw Error('gamma');
  return k===1?Math.sqrt(Math.PI):k===2?1:(k/2-1)*gamma2(k-2);
}
// Normal prior on the readout conditional on noise variance, equally
// weighted signs. Inverse-gamma(3/2, 3 sigma^2 / 2) for that variance.
function solver(y,prior){
  const {sigma,center,spread,offset,rate}=prior,n=y.length;
  const A=(sigma/spread)**2,B=(sigma/offset)**2,penalty=3*sigma*sigma+A*center*center;
  const c=Math.log(gamma2(n+2)/gamma2(n+3)*Math.sqrt(Math.PI)/Math.sqrt(2*Math.PI));
  const base=rate===0?-Infinity:c+Math.log(rate/(1-rate));
  const ll=y.map(q=>base-.5*q*q);
  const sy=y.reduce((a,b)=>a+b,0),syy=y.reduce((a,b)=>a+b*b,0);
  const out={};
  function fit(z){
    let x=0,xx=0,xy=0;
    for(let j=0;j<n;j++){x+=z[j];xx+=z[j]*z[j];xy+=z[j]*y[j]}
    let best=-Infinity,total=0,sa=0,sb=0,mode=-1,prob=0;
    for(let j=-1;j<n;j++){
      const u=j<0?0:z[j],v=j<0?0:y[j],m=n-(j>=0);
      const a=xx-u*u+A,b=x-u,d=m+B,t=sy-v,f=xy-u*v;
      const det=a*d-b*b,common=-.5*Math.log(det)+(j<0?0:ll[j]);
      for(let sign=-1;sign<=1;sign+=2){
        const e=f+sign*A*center,slope=(e*d-t*b)/det,bias=(a*t-e*b)/det;
        const loss=penalty+syy-v*v-slope*e-bias*t;
        const log=common-.5*(m+3)*Math.log(loss);
        if(log>best){
          const scale=Math.exp(best-log);total*=scale;sa*=scale;sb*=scale;prob*=scale;
          best=log;mode=j;
        }
        const w=Math.exp(log-best);
        total+=w;sa+=w*slope;sb+=w*bias;if(j>=0)prob+=w;
      }
    }
    out.log=best+Math.log(total);out.a=sa/total;out.b=sb/total;out.mode=mode;out.prob=prob/total;
    return out;
  }
  return fit;
}
function engine(ops,p){
  const X=p.X.concat(p.offers),cache=new Map();
  function col(i){
    if(cache.has(i))return cache.get(i);
    const z=new Float64Array(i<8?G:N),v=X[i],done=new Map();
    for(let j=0;j<(i<8?1:81);j++){
      const x=delay[j].map((s,b)=>v[4*s+b]),key=x.join(',');
      if(done.has(key)){const pos=done.get(key);z.set(z.subarray(pos,pos+G),j*G);continue}
      done.set(key,j*G);
      for(let g=0;g<G;g++)z[j*G+g]=value(graph[g],ops,x);
    }
    cache.set(i,z);return z;
  }
  function reader(prior){
    return (idx,y)=>{
      const C=idx.map(col),L=idx.every(i=>i<8)?G:N,fit=solver(y,prior);
      const a=new Float64Array(L),b=new Float64Array(L),log=new Float64Array(L),z=new Float64Array(y.length);
      let best=-Infinity;
      for(let j=0;j<L;j++){
        const g=j%G;
        for(let k=0;k<C.length;k++)z[k]=C[k][idx[k]<8?g:j];
        const q=fit(z);
        a[j]=q.a;b[j]=q.b;log[j]=q.log;best=Math.max(best,q.log);
      }
      let total=0;
      for(let j=0;j<L;j++)total+=log[j]=Math.exp(log[j]-best);
      if(!(total>0))throw Error('weights');
      function select(n){
        let pos=0,s=0;
        return ar(n,i=>{
          const goal=(i+.5)*total*(N/L)/n;
          while(pos+1<N&&s+log[pos%L]<goal){s+=log[pos%L];pos++}
          return {t:tree(pos),a:a[pos%L],b:b[pos%L]};
        });
      }
      const draws=select(64);
      return {programs:select(16).map(q=>({tree:q.t,ops})),peak:L/(N*total),
        forecast:id=>draws.map(q=>q.a*value(q.t,ops,p.offers[id])+q.b)};
    };
  }
  return reader;
}
const generic={center:0,spread:1.2,offset:.5,sigma:.04,rate:.02};
module.exports={solver,value,engine,generic};
