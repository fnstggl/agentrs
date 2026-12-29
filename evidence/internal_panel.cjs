'use strict';
const P=require('./prior.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 J=require('./probe.cjs'),Z=require('./probe_panel.cjs'),T=require('./temporal.cjs'),
 D=require('./moment_trial.cjs'),I=require('./internal.cjs'),fs=require('node:fs');
const {ar}=T;
function inherited(h){
 const m=J.infer(h.past.map(v=>W.world(v.i).practice[0]));
 const op=J.run(m,'adapt',Z.world(h.id,false).meter()).models[7];
 const gate=Z.switchPart(F.indices(h.id)[8].i);
 const tree=h.linked.arms.eight.trees[4];
 return {tree,ops:[op,gate]};
}
// The generator knows the internal state. The repair process receives only
// the earlier serialized estimate, external settings and scalar consequences.
function experiment(id,seed=16453317){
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
     return y+mag*ctrl*Math.tanh(a+sign*b);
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
function grade(base,p,w,solver,v,readout=false){
 const score=(a,rows,y)=>P.avg(I.fresh(base,solver.L[a],readout,rows,y,w.query).map((z,i)=>(z-w.truth[i])**2));
 const X=p.X.slice(),Y=p.y.slice(),loss=[];
 for(let i=0;i<=v.trace.length;i++){
    loss.push(score(v.edits[i],X,Y));
    if(i<v.trace.length){
      const id=v.trace[i][0];X.push(p.offers[id]);Y.push(w.replies[id]);
    }
 }
 const last=v.edits.at(-1),cold=score(last,p.X.concat(p.offers),p.y.concat(w.replies));
 const depth=last?solver.L[last].at.length:-1;
 return {loss,cold,depth};
}
function trial(h,seed){
 const t0=Date.now(),base=inherited(h),{p,worlds}=experiment(h.id,seed),t1=Date.now();
 const live=I.compile(base,p),out=I.compile(base,p,true),record={};
 for(const [name,w] of Object.entries(worlds)){
   const alt=worlds[name==='middle'?'deep':name==='deep'?'middle':name==='stable'?'outer':'stable'];
   function play(a,forced=null,source=w,policy='info'){
     const seen=new Set();
     return a.solve(j=>{
       if(j<0||j>=24||seen.size===8||seen.has(j))throw Error('intervention');
       seen.add(j);return source.replies[j];
     },forced,null,policy);
   }
   const active=play(live),ids=active.trace.map(t=>t[0]);
   const arms={active,grid:play(live,ar(8)),variance:play(live,null,w,'variance'),
     outer:play(out),outerSame:play(out,ids),cross:play(live,ids,alt),
     keep:{edits:ar(9,()=>0),trace:active.trace}};
   const result={};
   for(const [a,v] of Object.entries(arms)){
     const mark=grade(base,p,w,live,v,a.startsWith('outer'));
     result[a]={...mark,edits:v.edits,ids:v.trace.map(t=>t[0])};
   }
   const restart=live.infer(ar(32),p.y.concat(w.replies)).best;
   const ref=grade(base,p,w,live,{edits:[restart],trace:[]}).cold;
   record[name]={result,restart,ref,trace:active.trace};
 }
 return {id:h.id,record,count:live.count,times:[t1-t0,Date.now()-t1]};
}
function read(file){return fs.readFileSync(__dirname+'/'+file,'utf8').trim().split('\n').map(JSON.parse)}
module.exports={experiment,inherited,grade,trial,read};
if(require.main===module)for(const file of process.argv.slice(2))for(const h of read(file))console.log(JSON.stringify(trial(h)));
