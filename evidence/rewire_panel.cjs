'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),S=require('./span_panel.cjs'),
 P=require('./prior.cjs'),K=require('./span_host.cjs'),V=require('./hinge_panel.cjs'),J=require('./judge_panel.cjs'),
 L=require('./adapt_panel.cjs'),R=require('./rewire.cjs');
function one(h,key,original){
 const s=S.source(h,key),host=key==='smooth'?K:B,record={},site=P.rng(91341+h.id*511)()<.5?'middle':'deep';
 const decide=(X,Y)=>R.compare(s.tree,s.smooth,s.models,X,Y);
 const p=s.p,X=p.X.concat(p.offers.slice(0,8));
 const replay=decide(p.X.concat(p.X),p.y.concat(p.y));
 const cache=new Map();
 function build(tree){
    const key=JSON.stringify(tree);
    if(!cache.has(key))cache.set(key,['original','full'].map(name=>V.build({...s,tree},name)));
    return cache.get(key);
 }
 for(const kind of J.kinds){
   const w=host.experiment(h.id,kind,S.seed).worlds[kind==='stable'?kind:site];
   const y=p.y.concat(w.replies.slice(0,8)),d=decide(X,y);
   const seen=new Map();
   function evaluate(tree){
     const id=JSON.stringify(tree);
     if(seen.has(id))return seen.get(id);
     const pred=build(tree).map(eng=>L.evaluate(eng,p,w,w.replies));
     const v=['early','late'].map(t=>P.avg(w.truth.map((z,j)=>(z-(pred[0][t].robust[j]+pred[1][t].robust[j])/2)**2)));
     seen.set(id,v);return v;
   }
   const locked=evaluate(s.tree);
   const ref=original.data[key].record[kind].loss;
   if(locked[0]!==ref.early.robust||locked[1]!==ref.late.robust)throw Error('unmatched');
   record[kind]={d,locked,live:evaluate(d.tree),replay:evaluate(replay.tree)};
 }
 return {tree:s.tree,replay,record};
}
for(const f of process.argv.slice(2)){
 const old=A.read(f.replace('adaptbase_','adapt_'));
 for(const [i,h] of A.read(f).entries()){
    const t=Date.now(),corner=one(h,'corner',old[i]),smooth=one(h,'smooth',old[i]);
    console.log(JSON.stringify({id:h.id,corner,smooth,ms:Date.now()-t}));
 }
}
