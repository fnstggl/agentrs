'use strict';
const P=require('./prior.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 J=require('./probe.cjs'),Z=require('./probe_panel.cjs'),T=require('./temporal.cjs'),
 D=require('./moment_trial.cjs'),I=require('./internal.cjs'),fs=require('node:fs');
const {ar}=T;
const R=require('./reconsider.cjs'),U=require('./pursue.cjs'),A=require('./internal_panel.cjs');
const C=require('./challenge.cjs'),Z0=require('./reconsider_panel.cjs');
function experiment(id,kind,seed=74162687){
 const {i,g}=F.indices(id)[8],r=P.rng(seed+id*5311),law=W.world(i).law;
 const hidden=T.bind(g,F.clock(id)(g));
 const v=P.rng(477619+71*i),j=-.65+.48*v(),k=.17+.48*v(),d=v()<.5?-1:1;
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
       const bias=d*(.36*Math.abs(z-j)-.45*Math.abs(z-k)-.02);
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
 const eps=ar(2,()=>.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r()));
 return {p:{X,y:worlds.stable.first,offers},worlds,hidden,meter:()=>{let n=0;return x=>{
   if(x.length!==14||x[12]!==0||x[13]!==0||x.some(v=>!Number.isFinite(v)||Math.abs(v)>1)||n>=2)throw Error('experiment');
   return consequence(x,-1)+eps[n++];
 }}};
}

const E=require('./motif_engine.cjs'),trained=require('./motif_rules.json');
const clip=[0,.5,1,1,1,1];
function specs(){
 const {w,early,first,curve}=trained;
 // Reassign weights by a cyclic offset within each site. Preserve the
 // no-edit probability, multiset of weights and total mass at each site.
 const turn=w.map((v,i)=>i?w[1+112*Math.floor((i-1)/112)+(i-1+37)%112]:v);
 return {old:[null,null],clip:[clip,null],syntax:[null,w],functionOnly:[curve,null],
   clipSyntax:[clip,w],early:[first,early],foreign:[curve,turn],learn:[curve,w],
   same:[curve,w],grid:[curve,w]};
}
function evaluate(base,p,w,engines,details=false){
 const arms={},traces={};
 for(const [name,[q,weights]] of Object.entries(specs())){
   const e=engines.get(String(q)),ids=name==='same'?arms.old.ids:name==='grid'?ar(8):null;
   const used=new Set();
   const v=e.solve(j=>{
     if(used.has(j)||used.size>=8||j<0||j>=24)throw Error('budget');
     used.add(j);return w.replies[j];
   },ids,weights);
   const X=p.X.slice(),y=p.y.slice(),loss=[];
   function score(i,x,z){
     const yhat=E.fresh(base,e.L[i],false,x,z,w.query);
     return P.avg(yhat.map((b,j)=>(b-w.truth[j])**2));
   }
   for(let j=0;j<=8;j++){
      loss.push(score(v.edits[j],X,y));
      if(j<8){const i=v.trace[j][0];X.push(p.offers[i]);y.push(w.replies[i])}
   }
   const cold=score(v.edits[8],p.X.concat(p.offers),p.y.concat(w.replies));
   arms[name]={loss,cold,ids:v.trace.map(t=>t[0]),edits:v.edits};
   if(name==='learn'||details)traces[name]=v.trace;
 }
 return {arms,trace:traces.learn};
}
function setup(h){
 const {base,old,memory}=Z0.source(h),prior=R.diffuse(R.prior(base.ops,old,memory));
 const {p}=experiment(h.id,'familiar'),f=C.predict(base.ops,p,prior);
 // Same neutral prefix in all conditions. All policies get one common
 // re-identification from those rows, without any new experiment.
 const tree=R.tree(C.winner(f.robust)),b={tree,ops:base.ops};
 const engines=new Map();
 for(const [q] of Object.values(specs()))if(!engines.has(String(q)))engines.set(String(q),E.compile(b,p,q));
 return {base:b,p,engines};
}
function trial(h){
 const t0=Date.now(),{base,p,engines}=setup(h),t1=Date.now(),record={};
 const site=P.rng(54710+h.id*127)()<.5?'middle':'deep';
 for(const kind of ['familiar','changed','misleading','stable']){
    const env=experiment(h.id,kind);
    if(JSON.stringify(p)!==JSON.stringify(env.p))throw Error('prefix');
    record[kind]=evaluate(base,p,env.worlds[kind==='stable'?kind:site],engines);
 }
 return {id:h.id,tree:base.tree,site,record,times:[t1-t0,Date.now()-t1]};
}
module.exports={trial,setup,experiment,specs};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
