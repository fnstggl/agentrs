'use strict';
const H=require('./overlap_host.cjs'),J=require('./polarity_host.cjs'),D=require('./orientation.cjs'),
 G=require('./polarity_graph.cjs'),P=require('./prior.cjs');
function reader(models,p,ids,replies,preview){
 const X=p.X.concat(p.offers),ys=p.y.concat(replies);
 const d=D.select(models,[0,1,2,3,4,5,6,7,...ids.map(i=>i+8)],ys,X);
 // One graph to approximate the full refitted posterior mean on unseen inputs.
 // All labels come from selection. The preview is an unlabelled batch.
 const K=preview.length;
 const v=models.map(({graph},i)=>D.predict(graph,d.fits[i].soft,preview));
 const mean=Array.from({length:K},(_,j)=>v.reduce((s,t,i)=>s+t[j]*d.weights[i],0));
 const risk=v.map(t=>P.avg(t.map((x,i)=>(x-mean[i])**2)));
 const best=d.weights.indexOf(Math.max(...d.weights)),near=risk.indexOf(Math.min(...risk));
 return {best,near,objects:models.length};
}
function trial(h){
 require('./hinge.cjs').install();
 const ctx=J.stream(h.id),{p,cases}=H.family(h.id,ctx);
 const models=G.compile({...h.base,p},h.rule);
 const graph=j=>JSON.parse(JSON.stringify(models[j].graph));
 const arr=(n,f)=>Array.from({length:n},(_,j)=>f(j));
 const r=P.rng(572938+73*h.id);
 const preview=arr(24,i=>arr(13,()=>2*r()-1).concat(ctx.test[300+i]));
 const a=arr(8,i=>i),b=arr(8,i=>i+8),full=arr(24,i=>i);
 const out={id:h.id,candidates:models.length};
 const views=cases.map(w=>[a,b].map(t=>reader(models,p,t,t.map(i=>w.replies[i]),preview)));
 for(const [key,j] of [['related',0],['foreign',1]]){
   const w=cases[j],K={};
   for(const [t,ids] of [a,b].entries()){
     const other=t?a:b;
     const v=views[j][t],cross=views[j+2][t];
     const choices={best:v.best,near:v.near,cross:cross.best,crossNear:cross.near,keep:0};
     const memo=new Map();
     function loss(i,set){
       const id=i+':'+set.join();
       if(!memo.has(id)){
         const g=graph(i);
         const f=D.estimate(g,p.X.concat(set.map(k=>p.offers[k])),p.y.concat(set.map(k=>w.replies[k])));
         const pred=D.predict(g,f.soft,w.query);
         memo.set(id,P.avg(pred.map((z,l)=>(z-w.truth[l])**2)));
       }
       return memo.get(id);
     }
     for(const [n,i] of Object.entries(choices)){
       const l=K[n]??=[];
       l.push([i,loss(i,ids),loss(i,other),loss(i,full)]);
     }
   }
   const restart=D.select(models,arr(32,i=>i),p.y.concat(w.replies),p.X.concat(p.offers));
   const model=restart.weights.indexOf(Math.max(...restart.weights));
   const fresh=D.cold(graph(model),p.X.concat(p.offers),p.y.concat(w.replies),w.query).soft;
   K.restart=P.avg(fresh.map((v,i)=>(v-w.truth[i])**2));
   out[key]=K;
 }
 return out;
}
if(require.main===module){
 const fs=require('node:fs');
 for(const n of process.argv.slice(2))for(const row of fs.readFileSync(n,'utf8').trim().split('\n'))console.log(JSON.stringify(trial(JSON.parse(row))));
}
module.exports={reader,trial};
