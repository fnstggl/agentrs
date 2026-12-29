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
 const paths=[];
 for(const t of options.values()){
   const outside=paths.length>=local.length*4;
   const penalty=outside?Math.log(local.length/(8*(options.size-local.length))):0;
   function collect(node,site){
     const graph={tree:t,site,ops,rule};
     const variants=(site?E.levels:[0]).map(theta=>{
       function evalAt(q,k,j,d){
         if(typeof q==='number')return X[j][q];
         return D.evalNode(ops[q[0]],evalAt(q[1],k*2,j,d),evalAt(q[2],k*2+1,j,d))+(k===site?d:0);
       }
       return ar(Y.length,j=>evalAt(t,1,j,effect[j]*theta));
     });
     paths.push({graph,variants,penalty});
     if(site===0)return;
     if(typeof node[1]!=='number')collect(node[1],2*site);
     if(typeof node[2]!=='number')collect(node[2],2*site+1);
   }
   collect(t,0);collect(t,1);
 }
 return paths;
}
module.exports={rewire};
