'use strict';
// Grader only. The same initial steady-state readings are consistent
// with three dynamic explanations. The offer addresses never change.
const P=require('./prior.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 K=require('./span_host.cjs'),T=require('./temporal.cjs'),D=require('./moment_trial.cjs');
const {ar}=T;
function family(id){
 const key=(id%4<2)?'corner':'smooth',kind=(id%8<4)?'familiar':'changed';
 const {i,g}=F.indices(id)[8],lag=F.clock(id)(g),law=W.world(i).law;
 const r=P.rng(5813771+id*107),which=Math.floor(r()*4);
 const v=P.rng(477619+71*i),j=-.65+.48*v(),k=.17+.48*v(),d=v()<.5?-1:1;
 const shift=key==='smooth'?K.boundary(i):z=>d*(.36*Math.abs(z-j)-.45*Math.abs(z-k)-.02);
 const gain=(r()<.5?1:-1)*(.8+.4*r()),real=()=>2*r()-1,offset=real()*.25;
 const sign=r()<.5?-1:1,mag=(r()<.5?-1:1)*(.4+.32*r()),ctl=r()<.5?12:13,depth=r()<.5?1:2;
 const X=ar(8,()=>{const t=ar(4,real);return t.concat(t,t,0,0)});
 const offers=ar(24,()=>ar(14,real)),query=ar(96,()=>ar(14,real));
 const noise=ar(128,()=>.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r()));
 const cases=ar(3,step=>{
   const times=lag.slice();times[which]=(times[which]+step)%3;
   const tree=T.bind(g,times);
   function model(x,t=tree,n=0){
     if(typeof t==='number')return x[t];
     const a=model(x,t[1],n+1),b=model(x,t[2],n+1),f=law[t[0]];
     let z=D.evalNode(f,a,b);
     if(f.split){
       const [u,v,h]=f.split;
       z=D.evalNode({left:u*a+v*b>h+shift(v*a-u*b)?f.right:f.left},a,b);
     }
     const arg=a+sign*b;
     return n===depth?z+mag*x[ctl]*(kind==='changed'?Math.sign(arg)*Math.log1p(Math.abs(arg)):Math.tanh(arg)):z;
   }
   const y=X.concat(offers,query).map((x,j)=>offset+gain*model(x)+noise[j]);
   return {tree,first:y.slice(0,8),replies:y.slice(8,32),query,truth:y.slice(32)};
 });
 const y=cases[0].first;
 if(cases.some(w=>w.first.some((a,i)=>a!==y[i])))throw Error('distinguishable');
 return {p:{X,y,offers},cases,key,kind,which};
}
module.exports={family};
