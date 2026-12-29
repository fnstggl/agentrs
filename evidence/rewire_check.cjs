'use strict';
// Rival hypotheses must be allowed the same ability to explain responses.
// The first pass compares unedited base graphs. The second pass gives
// each base graph its own possible intervention programs before deciding.
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),S=require('./span_panel.cjs'),
 P=require('./prior.cjs'),K=require('./span_host.cjs'),V=require('./hinge_panel.cjs'),
 T=require('./temporal.cjs'),L=require('./adapt_panel.cjs'),R=require('./rewire.cjs'),
 C=require('./exceptions.cjs'),G=require('./retain.cjs'),assert=require('node:assert/strict');
function propose(s,y){
 const p=s.p,X=p.X.concat(p.offers.slice(0,8)),Y=p.y.concat(y);
 const first=R.compare(s.tree,s.smooth,s.models,X,Y);
 if(!first.changed)return {first,chosen:s.tree};
 const fit=t=>['original','full'].map(name=>{
   const e=V.build({...s,tree:t},name),state=e.e.infer(T.ar(16),Y,e.w);
   const model=e.pack(G.roster(state.posterior,state.best));
   const v=C.refit(model,X,Y,[]);
   return {log:v.log,work:v.work,edit:state.best};
 });
 const stay=fit(s.tree),move=fit(first.tree);
 const sum=v=>Math.max(...v)+Math.log(1+Math.exp(-Math.abs(v[0]-v[1])));
 const ratio=sum(move.map(v=>v.log))-sum(stay.map(v=>v.log))-Math.log(first.count-1);
 return {first,chosen:ratio>Math.log(32)?first.tree:s.tree,stay,move,ratio};
}
function run(h,key,kind,s){
 const host=key==='smooth'?K:B,site=P.rng(91341+h.id*511)()<.5?'middle':'deep';
 const w=host.experiment(h.id,kind,S.seed).worlds[kind==='stable'?kind:site];
 const pick=propose(s,w.replies.slice(0,8));
 const chosen=['original','full'].map(name=>L.evaluate(V.build({...s,tree:pick.chosen},name),s.p,w,w.replies));
 const loss=['early','late'].map(t=>P.avg(w.truth.map((z,j)=>(z-(chosen[0][t].robust[j]+chosen[1][t].robust[j])/2)**2)));
 return {pick,loss};
}
module.exports={propose,run};
if(require.main===module)for(const f of process.argv.slice(2)){
 const raw=A.read(f.replace('rewire_','adaptbase_'));
 for(const [i,r] of A.read(f).entries()){
   assert.equal(raw[i].id,r.id);
   const out={id:r.id};
   for(const key of ['corner','smooth']){
     const z=out[key]={};let s=null;
     for(const [kind,v] of Object.entries(r[key].record)){
       // Cache identical branches from the executed screen. Only trigger
       // a second evaluation when the initial screen would change a graph.
       if(!v.d.changed)continue;
       s??=S.source(raw[i],key);
       const a=run(raw[i],key,kind,s);
       assert.deepEqual(a.pick.first,v.d);
       assert.deepEqual(a.loss,a.pick.ratio>Math.log(32)?v.live:v.locked);
       z[kind]=a;
     }
   }
   console.log(JSON.stringify(out));
 }
}