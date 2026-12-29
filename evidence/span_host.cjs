'use strict';
const P=require('./prior.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 H=require('./clean_exam.cjs'),T=require('./temporal.cjs'),
 D=require('./moment_trial.cjs');
const {ar}=T;
function experiment(id,kind,seed){
 const {i,g}=F.indices(id)[8],r=P.rng(seed+id*5311),law=W.world(i).law;
 const hidden=T.bind(g,F.clock(id)(g));
 const shift=boundary(i);
 const real=()=>r()*2-1;
 const gain=(r()<.5?1:-1)*(.8+.4*r()),offset=real()*.25;
 const uFirst=r()<.5,sign=r()<.5?-1:1,mag=(r()<.5?-1:1)*(.4+.32*r());
 const point=()=>ar(12,real);
 const X=ar(8,()=>point().concat(0,0)),grid=[[-1,-1],[0,1],[1,-1],[-1,0],[1,1],[0,-1],[-1,1],[1,0]];
 const offers=ar(24,i=>point().concat(grid[i%8]));
 const query=ar(96,()=>point().concat(real(),real()));
 const noise=ar(128,()=>.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r()));
 function consequence(x,depth){
   function step(t,n){
     if(typeof t==='number')return x[t];
     const a=step(t[1],n+1),b=step(t[2],n+1),f=law[t[0]];
     let y;
     if(f.split){
       const [c,s,h]=f.split,z=s*a-c*b;
       const bias=shift(z);
       y=D.evalNode({left:c*a+s*b>h+bias?f.right:f.left},a,b);
     }else y=D.evalNode(f,a,b);
     if(depth!==n)return y;
     const ctrl=uFirst?x[12]:x[13];
     const z=a+sign*b;
     if(kind==='changed')return y+mag*ctrl*Math.sign(z)*Math.log1p(Math.abs(z));
     if(kind==='misleading')return y+mag*x[12]*x[13]*Math.tanh(1.8*a*b);
     return y+mag*ctrl*Math.tanh(z);
   }
   return offset+gain*step(hidden,0);
 }
 const worlds={};
 for(const [name,depth] of Object.entries({stable:-1,outer:0,middle:1,deep:2})){
   const y=X.concat(offers,query).map((x,i)=>consequence(x,depth)+noise[i]);
   worlds[name]={first:y.slice(0,8),replies:y.slice(8,32),query,truth:y.slice(32)};
   if(y.slice(0,8).some((z,i)=>z!==worlds.stable.first[i]))throw Error('prefix');
 }
 return {p:{X,y:worlds.stable.first,offers},worlds,hidden};
}
// Independent smooth family. No absolute-value knots. Apply it through
// calibration, the old device, target measurements and held-out queries.
function boundary(i){
 const r=P.rng(83411+i*99);
 const a=.075+.085*r(),omega=1.8+2.2*r(),phi=r()*Math.PI*2,b=.025+.035*r(),t=r()*Math.PI*2;
 return z=>a*Math.sin(omega*z+phi)+b*Math.cos((omega+1.4)*z+t);
}
function build(id){
 const {i,g}=F.indices(id)[8],{practice,law}=W.world(i),shift=boundary(i),f=law[1];
 const [a,b,h]=f.split;
 function fn(x,y){
   return D.evalNode({left:a*x+b*y>h+shift(b*x-a*y)?f.right:f.left},x,y);
 }
 const rows=practice[1].map(([x,y,z])=>[x,y,fn(x,y)+(z-D.evalNode(f,x,y))]);
 const channel={rows,budget(){
   let j=96;
   return x=>{
     if(j>=128||x.length!==2||x.some(v=>!(Math.abs(v)<=1)))throw Error('budget');
     const [u,v,y]=practice[1][j++];
     return fn(...x)+(y-D.evalNode(f,u,v));
   };
 }};
 function execute(t,x){
   if(typeof t==='number')return x[t];
   const l=execute(t[1],x),r=execute(t[2],x);
   return t[0]?fn(l,r):D.evalNode(law[0],l,r);
 }
 const old=H.direct(i,(_,x)=>execute(g,x)),w=old.twins[0],lag=F.clock(id)(g);
 const move=x=>x.map((_,j)=>x[j%4+4*((Math.floor(j/4)+3+w.lag[j%4]-lag[j%4])%3)]);
 const p={X:old.public.X,y:old.public.y,offers:old.public.offers.map(move)};
 const used=new Set();
 return {channel,p,read(j){
   if(used.has(j)||!Number.isInteger(j)||j<0||j>=24||used.size>=4)throw Error('purchase');
   used.add(j);return w.replies[j];
 }};
}
module.exports={build,experiment,boundary};
