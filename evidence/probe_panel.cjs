'use strict';
const T=require('./temporal.cjs'),P=require('./prior.cjs'),D=require('./moment_trial.cjs'),
 W=require('./tied.cjs'),H=require('./clean_exam.cjs'),F=require('./transit_panel.cjs'),
 U=require('./pursue.cjs'),A=require('./alternatives.cjs'),B=require('./agreement.cjs'),
 J=require('./probe.cjs'),R=require('./revision.cjs');
const {ar}=T;
// Simulation only. New corners and unseen wiring from the clock study.
// The shifted twin changes magnitudes, preserving signs, noise, clock, wiring and inputs.
function world(id,shift){
 const {i,g}=F.indices(id)[8],{law,practice}=W.world(i),a=law[0].left;
 const z=P.rng(934560+71*i);
 const coef=a.map((v,j)=>shift&&(j===1||j===2)?v*(j===1?.41:1.69):v);
 const noise=practice[0].map(([x,y,u])=>u-D.evalNode(law[0],x,y));
 const eps=ar(8,()=>.03*Math.sqrt(-2*Math.log(1-z()))*Math.cos(2*Math.PI*z()));
 const smooth=(x,y)=>D.evalNode({left:coef},x,y);
 const r=P.rng(477619+71*i),c=-.65+.48*r(),d=.17+.48*r(),sg=r()<.5?-1:1;
 function tree(t,x){
   if(typeof t==='number')return x[t];
   const l=tree(t[1],x),m=tree(t[2],x);
   if(!t[0])return smooth(l,m);
   const q=law[1],[u,v,b]=q.split,e=v*l-u*m;
   return D.evalNode({...q,split:[u,v,b+sg*(.36*Math.abs(e-c)-.45*Math.abs(e-d)-.02)]},l,m);
 }
 const h=H.direct(i,(_,x)=>tree(g,x)),o=h.twins[0],lag=F.clock(id)(g);
 const move=x=>x.map((_,j)=>x[j%4+4*((Math.floor(j/4)+3+o.lag[j%4]-lag[j%4])%3)]);
 const p={X:h.public.X,y:h.public.y,offers:h.public.offers.map(move)},w={...o,lag,query:o.query.map(move)};
 return {p,w,coef,reference:()=>practice[0].map(([x,y],j)=>[x,y,smooth(x,y)+noise[j]]),
    meter(){let n=0;const used=new Set();return j=>{
       if(used.has(j)||!J.grid[j]||n>=8)throw Error('purchase');
       used.add(j);return smooth(...J.grid[j])+eps[n++];
    }}};
}
function switchPart(i){
 const q=A.recover(H.corner(i).channel(1));
 return q.C?B.refine(q.model,q.rows,q.base):q.model;
}
function trial(id){
 const t0=Date.now(),past=F.pastPrograms(id),middle=Date.now(),mem=U.remember(past.map(q=>q.tree)).mix;
 const history=past.map(v=>W.world(v.i).practice[0]),m=J.infer(history);
 const i=F.indices(id)[8].i,q=switchPart(i),start=Date.now();
 function test(shift){
   const host=world(id,shift),{p,w}=host,arms={},runs={},times={};
   for(const a of ['scale','ridge','adapt','rigid','fixed']){
     const b=Date.now();
     runs[a]=J.run(m,a==='fixed'?'adapt':a,host.meter(),a==='fixed'?runs.scale.trace.map(t=>t.id):[]);
     times[a]=Date.now()-b;
   }
   function deploy(name,model,fixed=null){
     const ops=[model,q],c=U.compiler(p,ops),used=new Set(),t=Date.now();
     const v=c.solve(mem,()=>false,fixed)(j=>{
       if(used.size>=4||used.has(j)||!Number.isInteger(j)||j<0||j>=24)throw Error('offer');
       used.add(j);return w.replies[j];
     });
     F.grade(v,p,w,ops);
     arms[name]={...v,states:undefined,component:J.energy(model.left.map((x,j)=>x-host.coef[j])),ms:Date.now()-t};
   }
   for(const n of [5,8]){
     for(const a of ['scale','ridge','adapt','rigid','fixed'])deploy(a+n,runs[a].models[n-1]);
     deploy('same'+n,runs.fixed.models[n-1],arms['scale'+n].trace.map(t=>t[0]));
   }
   deploy('full',R.surface(host.reference()).p);
   const probes=Object.fromEntries(Object.entries(runs).map(([a,v])=>[a,v.trace.map(t=>[t.id,t.mean,t.y,t.free])]));
   return {probes,arms,times};
 }
 const linked=test(false),shifted=test(true);
 return {id,past,sign:m.signed,linked,shifted,times:[middle-t0,start-middle,Date.now()-start]};
}
module.exports={world,switchPart,trial};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(trial(+id)));
