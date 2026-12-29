'use strict';
const B=require('./motif_panel.cjs'),E=require('./motif_engine.cjs'),T=require('./temporal.cjs'),
 P=require('./prior.cjs'),A=require('./internal_panel.cjs'),Z=require('./reconsider_panel.cjs'),
 R=require('./reconsider.cjs'),C=require('./challenge.cjs'),H=require('./retain.cjs');
const {ar}=T,seed=81251337,kinds=['familiar','changed','misleading','stable'];
function setup(h){
 const {base,old,memory}=Z.source(h),prior=R.diffuse(R.prior(base.ops,old,memory));
 const {p}=B.experiment(h.id,'familiar',seed),f=C.predict(base.ops,p,prior);
 const tree=R.tree(C.winner(f.robust)),b={tree,ops:base.ops},engines={};
 for(const a of ['learn','early','old']){
   const [curve,w]=B.specs()[a],e=E.compile(b,p,curve);
   engines[a]={w,e,pack:H.compile(b,e.L,w)};
 }
 return {b,p,engines};
}
function episode(setup,w){
 const {p,b,engines}=setup;
 const err=z=>P.avg(Array.from(z,(v,j)=>(v-w.truth[j])**2));
 const prefix=E.fresh(b,null,false,p.X,p.y,w.query);
 const no=err(prefix),arms={};
 for(const a of ['learn','early','old','grid']){
   const {w:prior,e,pack}=engines[a==='grid'?'learn':a];
   const used=new Set();
   const v=e.solve(j=>{
      if(used.has(j)||j<0||j>=24||used.size===8)throw Error('purchase');
      used.add(j);return w.replies[j];
   },a==='grid'?ar(8):null,prior);
   const ids=v.trace.map(t=>t[0]),stages=[];
   for(const n of [1,2,4,8]){
     const X=p.X.concat(ids.slice(0,n).map(i=>p.offers[i])),y=p.y.concat(ids.slice(0,n).map(i=>w.replies[i]));
     const state=e.infer(ar(8).concat(ids.slice(0,n).map(i=>i+8)),y,prior);
     if(state.best!==v.edits[n])throw Error('leader');
     const list=H.roster(state.posterior,state.best),model=pack(list);
     function grade(x,z){
        const f=H.fit(model,x,z),o=H.predictions(model,f,w.query,state.best);
        const d=Object.fromEntries(Object.entries(o).map(([k,q])=>[k,err(q)]));
        d.half=err(o.map.map((t,j)=>(t+prefix[j])/2));
        return d;
     }
     const loss=grade(X,y);
     const item={n,best:state.best,list,loss};
     if(a!=='learn')item.loss={joint:loss.joint,map:loss.map};
     if(n===8)item.cold=grade(p.X.concat(p.offers),p.y.concat(w.replies));
     stages.push(item);
   }
   arms[a]={ids,stages};
 }
 return {no,arms};
}
function trial(h){
 const start=Date.now(),s=setup(h),t=Date.now(),site=P.rng(595380+h.id*311)()<.5?'middle':'deep',record={};
 for(const k of kinds){
   const env=B.experiment(h.id,k,seed);
   if(JSON.stringify(s.p)!==JSON.stringify(env.p))throw Error('prefix');
   record[k]=episode(s,env.worlds[k==='stable'?k:site]);
 }
 return {id:h.id,tree:s.b.tree,site,record,times:[t-start,Date.now()-t]};
}
module.exports={setup,episode,trial,seed,kinds};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
