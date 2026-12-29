'use strict';
const F=require('./transit_panel.cjs'),T=require('./temporal.cjs'),W=require('./tied.cjs'),
 P=require('./prior.cjs'),D=require('./moment_trial.cjs'),K=require('./span_host.cjs'),S=require('./span_panel.cjs');
function meter(id,key){
 const {i,g}=F.indices(id)[8],law=W.world(i).law,t=T.bind(g,F.clock(id)(g));
 const r=P.rng(477619+71*i),j=-.65+.48*r(),k=.17+.48*r(),d=r()<.5?-1:1;
 const shift=key==='smooth'?K.boundary(i):z=>d*(.36*Math.abs(z-j)-.45*Math.abs(z-k)-.02);
 const u=P.rng(S.seed+id*5311),gain=(u()<.5?1:-1)*(.8+.4*u()),offset=(u()*2-1)*.25;
 function run(t,x){
   if(typeof t==='number')return x[t];
   const a=run(t[1],x),b=run(t[2],x),v=law[t[0]];
   if(!v.split)return D.evalNode(v,a,b);
   const [c,s,h]=v.split;
   return D.evalNode({left:c*a+s*b>h+shift(s*a-c*b)?v.right:v.left},a,b);
 }
 const z=P.rng(813103+id*97),seen=new Set();
 return x=>{
   if(seen.size>=2||x.length!==14||x.some(a=>!(Math.abs(a)<=1))||x[12]!==0||x[13]!==0||seen.has(JSON.stringify(x)))throw Error('neutral purchase');
   seen.add(JSON.stringify(x));
   return offset+gain*run(t,x)+.03*Math.sqrt(-2*Math.log(1-z()))*Math.cos(2*Math.PI*z());
 };
}
module.exports={meter};
