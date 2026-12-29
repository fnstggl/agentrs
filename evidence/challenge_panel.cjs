'use strict';
const P=require('./prior.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 J=require('./probe.cjs'),Z=require('./probe_panel.cjs'),T=require('./temporal.cjs'),
 D=require('./moment_trial.cjs'),I=require('./internal.cjs'),fs=require('node:fs');
const {ar}=T;
const R=require('./reconsider.cjs'),U=require('./pursue.cjs'),A=require('./internal_panel.cjs');
const C=require('./challenge.cjs'),Z0=require('./reconsider_panel.cjs');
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
 const eps=ar(2,()=>.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r()));
 return {p:{X,y:worlds.stable.first,offers},worlds,hidden,meter:()=>{let n=0;return x=>{
   if(x.length!==14||x[12]!==0||x[13]!==0||x.some(v=>!Number.isFinite(v)||Math.abs(v)>1)||n>=2)throw Error('experiment');
   return consequence(x,-1)+eps[n++];
 }}};
}
function trials(id,shift){
 const h=experiment(id,21546287);
 if(!shift)return h;
 const r=P.rng(127422+id*7),s=Math.floor(4*r()),t=1+Math.floor(2*r());
 const move=x=>x.map((v,j)=>j<12&&j%4===s?x[(j+12-4*t)%12]:v);
 const old=h.meter;h.meter=()=>{const f=old();return x=>f(x.map((v,j)=>j<12&&j%4===s?x[(j+4*t)%12]:v))};
 const remap=f=>typeof f==='number'?(f%4===s?(f+4*t)%12:f):[f[0],remap(f[1]),remap(f[2])];
 h.p.X=h.p.X.map(move);h.p.offers=h.p.offers.map(move);
 h.hidden=remap(h.hidden);
 for(const w of Object.values(h.worlds))w.query=w.query.map(move);
 return h;
}

function history(id){
 const past=F.pastPrograms(id),memory=U.remember(past.map(t=>t.tree)).mix;
 const m=J.infer(past.map(t=>W.world(t.i).practice[0])),env=Z.world(id,false);
 const op=J.run(m,'adapt',env.meter(),[],5).models[4];
 const gate=Z.switchPart(F.indices(id)[8].i);
 const z=U.compiler(env.p,[op,gate]).solve(memory)(j=>env.w.replies[j]);
 const adapt5={trace:z.trace,trees:z.trees};
 return {id,past,linked:{arms:{adapt5}}};
}
function score(base,p,w,screen,v){
 const X=p.X.concat(screen.map(a=>a.x),v.paid.map(j=>p.offers[j])),y=p.y.concat(screen.map(a=>a.reply),v.paid.map(j=>w.replies[j]));
 const L=I.language(base.tree);
 function loss(t,x,b){return P.avg(I.fresh(base,L[t],false,x,b,w.query).map((z,i)=>(z-w.truth[i])**2))}
 return {paid:v.paid,edit:v.edits[8],loss:v.edits.map((e,i)=>i<screen.length?null:loss(e,X.slice(0,i+8),y.slice(0,i+8))),
   cold:loss(v.edits[8],p.X.concat(p.offers),p.y.concat(w.replies))};
}
function trial(h){
 const start=Date.now(),{base,old,memory}=Z0.source(h);
 const prior=R.prior(base.ops,old,memory),soft=R.diffuse(prior),begin=Date.now();
 function one(shift){
   const {p,worlds,hidden,meter}=trials(h.id,shift),f=C.predict(base.ops,p,soft);
   const paired=C.investigate(base,p,soft,meter(),false,f);
   const control=C.investigate(base,p,soft,meter(),true,f);
   const legacy=R.choose(base,prior,p);
   const plain=R.tree(C.winner(f.point));
   if(JSON.stringify(plain)!==JSON.stringify(legacy.flex))throw Error('point reader mismatch');
   const jobs={keep:{tree:base.tree},plain:{tree:plain},shapes:{tree:legacy.shapes},
     robust:{tree:R.tree(C.winner(f.robust))},random:control,active:paired};
   const cache=new Map(),record={};
   for(const [name,{tree,trace=[]}] of Object.entries(jobs)){
     const key=JSON.stringify([tree,trace]);
     if(cache.has(key)){record[name]=cache.get(key);continue}
     const b={tree,ops:base.ops},cases={};
     for(const k of ['middle','deep','stable']){
       const w=worlds[k],seen=new Set();
       const v=C.play(b,p,trace,j=>{
         if(seen.has(j)||seen.size+trace.length>=8||!Number.isInteger(j)||j<0||j>=24)throw Error('purchase');
         seen.add(j);return w.replies[j];
       });
       cases[k]=score(b,p,w,trace,v);
     }
     record[name]={tree,trace,cases};cache.set(key,record[name]);
   }
   return {record,hidden,unique:cache.size};
 }
 const steady=one(false),changed=one(true);
 return {id:h.id,steady,changed,times:[begin-start,Date.now()-begin]};
}
module.exports={history,trial,trials};
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h)));
