'use strict';
// Learn which terms disappear, vary continuously or recur up to sign.
// All functions in this file receive only paid responses and a probe interface.
const {ar}=require('./temporal.cjs'),{avg}=require('./prior.cjs');
const features=(x,y)=>[1,x,y,x*y,x*x,y*y,x*x*y,x*y*y,x*x*x,y*y*y];
const dot=(a,b)=>{let v=0;for(let j=0;j<a.length;j++)v+=a[j]*b[j];return v};
const square=x=>x*x,noise=.03**2;
function gaussian(v,m=v.map(()=>0),w=1){
 return {m,w,C:v.map((x,i)=>v.map((_,j)=>i===j?x:0))};
}
function forecast(s,x){
 const c=s.C.map(row=>dot(row,x)),v=noise+dot(c,x);
 return {u:dot(s.m,x),v,k:c.map(a=>a/v),C:s.C.map((row,i)=>row.map((a,j)=>a-c[i]*c[j]/v))};
}
function posterior(states,x,y){
 const h=states.map(s=>forecast(s,x)),l=h.map(({u,v},i)=>Math.log(states[i].w)-.5*(Math.log(v)+square(y-u)/v));
 const best=Math.max(...l),w=l.map(z=>Math.exp(z-best)),sum=w.reduce((s,a)=>s+a,0);
 return h.map(({u,k,C},i)=>({w:w[i]/sum,m:k.map((a,j)=>states[i].m[j]+a*(y-u)),C}));
}
function infer(past){
 const fits=past.map(rows=>rows.reduce((s,[x,y,z])=>posterior(s,features(x,y),z),[gaussian(ar(10,()=>2))])[0]);
 const detail=ar(10,j=>{
    const e=avg(fits.map(s=>s.C[j][j])),a=fits.map(s=>Math.abs(s.m[j])),u=avg(a);
    const v=avg(a.map(square)),r=avg(a.map(x=>square(x-u)));
    return {j,e,u,v,r,mode:v<4*e?'zero':v>16*e&&r<Math.max(4*e,.01*v)?'sign':'free'};
 });
 const signed=detail.filter(d=>d.mode==='sign').sort((a,b)=>b.v-a.v).slice(0,3).map(d=>d.j);
 const diag=detail.map(d=>d.mode==='zero'?0:Math.max(.002,d.v-d.e));
 const V=detail.map((d,j)=>signed.includes(j)?Math.max(d.e/fits.length,d.r-d.e,1e-6):diag[j]);
 const K=2**signed.length,atoms=ar(K,i=>gaussian(V,detail.map(d=>{
    const b=signed.indexOf(d.j);return b<0?0:((i>>b)&1?d.u:-d.u);
 }),1/K));
 return {detail,signed,diag,atoms};
}
function prior(memory,kind){
 const {atoms,diag}=memory;
 if(kind==='ridge')return [gaussian(ar(10,i=>i<6?.15:0))];
 if(kind==='scale')return [gaussian(diag)];
 if(kind==='rigid')return atoms;
 if(kind!=='adapt')throw Error('prior');
 return atoms.map(s=>({...s,w:.8*s.w})).concat(gaussian(diag,undefined,.2));
}
// Exact moments on the uniform input square.
const powers=[[0,0],[1,0],[0,1],[1,1],[2,0],[0,2],[2,1],[1,2],[3,0],[0,3]];
const moment=n=>n%2?0:1/(n+1);
const metric=powers.map(([x,y])=>powers.map(([a,b])=>moment(x+a)*moment(y+b)));
function energy(v){let q=0;for(let i=0;i<10;i++)q+=v[i]*dot(metric[i],v);return q}
const center=s=>ar(10,j=>s.reduce((z,a)=>z+a.w*a.m[j],0));
const grid=ar(25,j=>[(j%5-2)/2,(Math.floor(j/5)-2)/2]);
const quadrature=[[0,8/15],...[1,-1].flatMap(a=>[[-1],[1]].map(([b])=>[a*Math.sqrt(5+b*Math.sqrt(10)),(7-2*b*Math.sqrt(10))/60]))];
// Approximate expected decrease in integrated squared loss from one observation.
// E[||posterior mean - current mean||^2], averaging within and between models.
function gain(s,x){
 const b=center(s),f=s.map(a=>forecast(a,x)),val=ar(10,()=>0),w=ar(s.length,()=>0);
 let risk=0;
 for(let h=0;h<s.length;h++){
   if(s[h].w<1e-10)continue;
   for(const [z,p] of quadrature){
     const y=f[h].u+z*Math.sqrt(f[h].v);
     let den=0;
     for(let i=0;i<s.length;i++)den+=w[i]=s[i].w*Math.exp(-.5*square(y-f[i].u)/f[i].v)/Math.sqrt(f[i].v);
     for(let j=0;j<10;j++){
       let a=0;
       for(let i=0;i<s.length;i++)a+=w[i]*(s[i].m[j]+f[i].k[j]*(y-f[i].u));
       val[j]=a/den-b[j];
     }
     risk+=s[h].w*p*energy(val);
   }
 }
 return risk;
}
function run(memory,kind,ask,forced=[],limit=8){
 let s=prior(memory,kind);
 const trace=[],models=[];
 for(let n=0;n<limit;n++){
   const gains=grid.map((v,j)=>trace.some(t=>t.id===j)?-1:gain(s,features(...v)));
   const id=forced[n]??gains.indexOf(Math.max(...gains)),x=features(...grid[id]);
   if(!(gains[id]>=0))throw Error('probe');
   const mean=dot(center(s),x),forecasts=s.map(a=>[a.w,dot(a.m,x)]);
   const y=ask(id);
   s=posterior(s,x,y);
   trace.push({id,mean,forecasts,y,gain:gains[id],free:kind==='adapt'?s.at(-1).w:null});
   models.push({left:center(s)});
 }
 return {trace,models};
}
module.exports={features,grid,prior,infer,run,energy,posterior,center,gain};
