'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),F=require('./transit_panel.cjs'),
 E=require('./motif_engine.cjs'),P=require('./prior.cjs'),W=require('./tied.cjs'),Z=require('./reconsider_panel.cjs'),
 T=require('./retain_panel.cjs'),H=require('./retain.cjs'),G=require('./hinge.cjs'),R=require('./reconsider.cjs'),
 J=require('./probe.cjs'),C=require('./challenge.cjs'),L=require('./clean_exam.cjs'),O=require('./alternatives.cjs');
const seed=33273001;
function recover(h){
 G.install();
 const {base,old,memory}=Z.source(h),i=F.indices(h.id)[8].i;
 const q=O.recover(L.corner(i).channel(1)),m=J.infer(h.past.map(t=>W.world(t.i).practice[0]));
 const models=G.learn(base.ops[1],q.rows,m);
 const {p}=B.experiment(h.id,'stable',seed);
 const prior=R.diffuse(R.prior(base.ops,old,memory));
 const tree=R.tree(C.winner(C.predict(base.ops,p,prior).robust));
 return {p,tree,models:{original:base.ops[1],...models},smooth:base.ops[0],count:q.rows.length};
}
function build(s,name){
 const b={tree:s.tree,ops:[s.smooth,s.models[name]]},[curve,w]=B.specs().learn;
 const e=E.compile(b,s.p,curve),pack=H.compile(b,e.L,w);
 return {b,e,w,pack};
}
function execute(eng,p,read,forced){
 const {e,w}=eng;
 const obs=[],used=new Set();
 const result=e.solve(i=>{
   if(used.has(i)||!Number.isInteger(i)||i<0||i>=24||obs.length>=8)throw Error('budget');
   const y=read(i);used.add(i);obs.push(y);return y;
 },forced,w);
 const ids=Array.from(used),stages=[];
 for(const n of [1,2,4,8]){
   const y=p.y.concat(obs.slice(0,n));
   const state=e.infer(Array.from({length:8},(_,i)=>i).concat(ids.slice(0,n).map(i=>8+i)),y,w);
   stages.push({n,best:state.best,list:H.roster(state.posterior,state.best)});
 }
 return {ids,stages};
}
function grade(eng,p,w,out){
 const err=z=>P.avg(Array.from(z,(v,i)=>(v-w.truth[i])**2));
 const loss=[err(E.fresh(eng.b,null,false,p.X,p.y,w.query))];
 const fit=(stage,ids)=>{
   const X=p.X.concat(ids.map(i=>p.offers[i])),Y=p.y.concat(ids.map(i=>w.replies[i]));
   const model=eng.pack(stage.list);
   return err(H.predictions(model,H.fit(model,X,Y),w.query,stage.best).joint);
 };
 for(const stage of out.stages)loss.push(fit(stage,out.ids.slice(0,stage.n)));
 return {...out,loss,cold:fit(out.stages.at(-1),Array.from({length:24},(_,i)=>i))};
}
function trial(h){
 const start=Date.now(),s=recover(h),at=Date.now(),record={},size={};
 const site=P.rng(512033+h.id*311)()<.5?'middle':'deep';
 for(const name of Object.keys(s.models)){
   const eng=build(s,name);
   size[name]=s.models[name].segments?.length/2-1||0;
   for(const kind of T.kinds){
     const env=B.experiment(h.id,kind,seed),w=env.worlds[kind==='stable'?kind:site];
     const r=record[kind]??={};
     const run=forced=>grade(eng,s.p,w,execute(eng,s.p,i=>w.replies[i],forced));
     r[name]=run(null);
     if(name==='full')r.fixed=run(r.original.ids);
   }
 }
 return {id:h.id,site,size,count:s.count,tree:s.tree,models:s.models,record,times:[at-start,Date.now()-at]};
}
module.exports={seed,recover,build,execute,grade,trial};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
