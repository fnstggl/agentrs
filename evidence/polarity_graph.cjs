'use strict';
// Search over graph location and sensor wiring. A signed amplitude has a
// symmetric prior. A learned rule can only change joint predictions.
const W=require('./polarity.cjs'),R=require('./rewire.cjs'),D=require('./moment_trial.cjs'),
 E=require('./motif_engine.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function run(g,x,theta){
 const effect=theta*x[12]*W.run(g.rule,x[13]);
 function visit(t,j){
   if(typeof t==='number')return x[t];
   const y=D.evalNode(g.ops[t[0]],visit(t[1],2*j),visit(t[2],2*j+1));
   return j===g.site?y+effect:y;
 }
 return visit(g.tree,1);
}
function sites(t,j=1){
 return typeof t==='number'?[]:[j,...sites(t[1],2*j),...sites(t[2],2*j+1)];
}
function compile(s,rule){
 const X=s.p.X.concat(s.p.offers),models=[];
 for(const tree of R.mutate(s.tree)){
   const ops=[s.smooth,s.models.full];
   for(const site of [0,...sites(tree)]){
     const graph={tree,site,ops,rule:site?rule:[]};
     const variants=(site?E.levels:[0]).map(t=>X.map(x=>run(graph,x,t)));
     models.push({graph,variants});
   }
 }
 return models;
}
function posterior(models,ids,y,noEdit=false){
 const rows=[];let peak=-Infinity;
 for(const [k,m] of models.entries()){
   if(noEdit&&m.graph.site)continue;
   const log=Math.log((m.graph.site?.85/3:.15)/m.variants.length);
   for(const col of m.variants){
     const {a,b,err,d}=E.affine(ids.map(i=>col[i]),y);
     const l=log-.5*Math.log(d)-.5*(ids.length+3)*Math.log(.016+err);
     peak=Math.max(l,peak);rows.push({k,col,a,b,l});
   }
 }
 let z=0;
 const mass=new Float64Array(models.length);
 for(const r of rows){z+=r.w=Math.exp(r.l-peak);mass[r.k]+=r.w}
 const best=mass.indexOf(Math.max(...mass));
 function forecast(j){
   let u=0,v=0,x=-Infinity,p=-Infinity,first,second;
   for(const r of rows){
     const f=r.a*r.col[j+8]+r.b;u+=r.w*f;v+=r.w*f*f;
     if(r.w>p){x=p;second=first;p=r.w;first=f}
     else if(r.w>x){x=r.w;second=f}
   }
   return [j,u/z,Math.max(0,v/z-(u/z)**2),first,second];
 }
 return {best,confidence:mass[best]/z,forecast,graph:models[best].graph,work:rows.length};
}
function investigate(models,p,buy,forced=null,noEdit=false){
 const at=ar(8),y=p.y.slice(),trace=[],free=ar(24);let work=0;
 for(let i=0;i<8;i++){
   const state=posterior(models,at,y,noEdit);
   const action=forced?state.forecast(forced[i]):free.map(state.forecast).sort((a,b)=>b[2]-a[2]||a[0]-b[0])[0];
   if(!free.includes(action[0]))throw Error('duplicate');
   const reply=buy(action[0]);
   free.splice(free.indexOf(action[0]),1);
   at.push(action[0]+8);y.push(reply);trace.push([...action,reply]);work+=state.work;
 }
 const final=posterior(models,at,y,noEdit);
 return {at,y,trace,work:work+final.work,graph:JSON.parse(JSON.stringify(final.graph))};
}
// A single executable graph. No fitted readout, response coefficient,
// particle set, donor or original learner passed to the fresh fit.
function fit(graph,X,y,Q){
 const g=JSON.parse(JSON.stringify(graph));
 let best;
 for(const t of g.site?E.levels:[0]){
    const q=E.affine(X.map(x=>run(g,x,t)),y);
    if(!best||q.err<best.err)best={...q,t};
 }
 return Q.map(x=>best.b+best.a*run(g,x,best.t));
}
module.exports={compile,posterior,investigate,fit,run};
