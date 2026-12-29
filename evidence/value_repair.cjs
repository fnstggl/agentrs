'use strict';
// Reopen the sensor graph if a new program explains the same purchases
// substantially better. No use of query locations or simulator labels.
const G=require('./polarity_graph.cjs'),W=require('./polarity.cjs'),D=require('./moment_trial.cjs'),
 E=require('./motif_engine.cjs'),R=require('./rewire.cjs'),{ar}=require('./temporal.cjs');
function fillings(tree){
 const out=[],a=[];
 function place(){
   if(a.length===4){
     for(let i=0;i<8;i++){
       let k=0,j=0;
       const visit=t=>typeof t==='number'?a[k++]:[(i>>j++)&1,visit(t[1]),visit(t[2])];
       out.push(visit(tree));
     }
   }else for(let i=0;i<4;i++)if(!a.includes(i)){a.push(i);place();a.pop()}
 }
 place();return out;
}
function affinities(z,y){
 const n=z.length,{a,b,d,err}=E.affine(z,y);
 const scale=.016+err,s=-.5*(n+3),plain=s*Math.log(scale)-.5*Math.log(d);
 let mass=.65,u=0;
 for(let i=0;i<n;i++)u+=z[i]/n;
 for(let j=0;j<n;j++){
    const det=1+99*(1-1/n-(z[j]-u)**2/d);
    const e=y[j]-a*z[j]-b;
    mass+=.35/n*Math.pow(Math.max(.016,scale-99*e*e/det)/scale,s)/Math.sqrt(det);
 }
 return [plain,plain+Math.log(mass)];
}
function rewire(base,rule,X,Y){
 const {tree,smooth,models}=base,ops=[smooth,models.full];
 const options=new Map();
 function add(t){const key=JSON.stringify(t);if(!options.has(key))options.set(key,t)}
 const local=R.mutate(tree);
 for(const t of local)add(t);
 const rank=fillings(tree).map(t=>{
   const z=X.slice(0,8).map(x=>G.run({ops,tree:t,site:0,rule:[]},x,0));
   return {t,v:affinities(z,Y.slice(0,8))[1]};
 }).sort((a,b)=>b.v-a.v);
 function retime(t,h){
   if(typeof t==='number')return t%4+4*(Math.floor(h/3**(t%4))%3);
   return [t[0],retime(t[1],h),retime(t[2],h)];
 }
 for(const t of [tree,...rank.slice(0,3).map(a=>a.t)])for(let h=0;h<81;h++)add(retime(t,h));
 const effect=X.map(x=>x[12]*W.run(rule,x[13]));
 const best=()=>[{v:-Infinity},{v:-Infinity}],near=best(),far=best();
 let index=0;
 for(const t of options.values()){
   const sitesHere=[];
   function visit(u,k){if(typeof u!=='number'){sitesHere.push(k);visit(u[1],k*2);visit(u[2],k*2+1)}}
   visit(t,1);
   for(const site of [0,...sitesHere]){
     const levels=site?E.levels:[0],score=[-Infinity,-Infinity];
     function evalAt(node,k,j,d){
       if(typeof node==='number')return X[j][node];
       return D.evalNode(ops[node[0]],evalAt(node[1],k*2,j,d),evalAt(node[2],k*2+1,j,d))+(k===site?d:0);
     }
     for(const theta of levels){
       const z=ar(Y.length,j=>evalAt(t,1,j,effect[j]*theta));
       const v=affinities(z,Y);
       for(let q=0;q<2;q++)score[q]=Math.max(score[q],v[q])+Math.log1p(Math.exp(-Math.abs(score[q]-v[q])));
     }
     for(let q=0;q<2;q++){
        const v=score[q]+Math.log((site?.85/3:.15)/levels.length),item={v,g:{tree:t,ops,rule,site}};
        if(index<local.length&&v>near[q].v)near[q]=item;
        if(index>=local.length&&v>far[q].v)far[q]=item;
     }
   }
   index++;
 }
 return {near,far,extra:options.size-local.length,local:local.length};
}
module.exports={fillings,affinities,rewire};
