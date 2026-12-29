'use strict';
// Posterior prediction after a cold fit on a frozen roster. No grade inputs
// enter structure selection. The export contains neither coefficients nor
// likelihoods from the search.
const E=require('./motif_engine.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs');
function roster(post,best,n=32){
 const keep=new Set([0,best]);let j=0,s=0;
 for(let t=0;t<n;t++){
   while(j+1<post.length&&s+post[j]<(t+.5)/n)s+=post[j++];
   keep.add(j);
 }
 return [...keep];
}
function compile(base,L,w){
 const priors=w||L.map((_,j)=>j?.8/(L.length-1):.2);
 function exportModel(ids){
   return JSON.parse(JSON.stringify({base,entries:ids.map(j=>({j,edit:L[j],prior:priors[j]}))}));
 }
 return exportModel;
}
function fit(model,X,y){
 const states=[];
 let best=-Infinity;
 for(const {j,edit,prior} of model.entries){
   const levels=j?E.levels:[0];
   let ml=null;
   const options=[];
   for(const theta of levels){
     const f=E.affine(X.map(x=>E.run(model.base,edit,theta,x)),y);
     const z=Math.log(prior/levels.length)-.5*Math.log(f.d)-.5*(y.length+3)*Math.log(.016+f.err);
     const a={theta,...f,z};
     if(!ml||f.err<ml.err)ml=a;
     best=Math.max(best,z);options.push(a);
   }
   states.push({j,edit,ml,options});
 }
 let total=0;
 for(const s of states){
   s.mass=0;for(const a of s.options){a.mass=Math.exp(a.z-best);s.mass+=a.mass}
   total+=s.mass;
 }
 return {states,total};
}
function predictions(model,fitted,Q,leader){
 const {states,total}=fitted;
 const joint=new Float64Array(Q.length),hardScale=joint.slice(),hardTree=joint.slice();
 let map,keep;
 for(const {j,edit,ml,options,mass} of states){
   const main=j===leader;
   function predict(a,k){return a.b+a.a*E.run(model.base,edit,a.theta,Q[k])}
   const v=Q.map((_,k)=>predict(ml,k));
   if(main)map=v;
   if(!j)keep=v;
   for(let k=0;k<Q.length;k++)hardScale[k]+=mass/total*v[k];
   for(const a of options){
     if(a.mass<1e-12*total&&(!main||a.mass<1e-12*mass))continue;
     for(let k=0;k<Q.length;k++){
       const z=a===ml?v[k]:predict(a,k);
       joint[k]+=a.mass/total*z;
       if(main)hardTree[k]+=a.mass/mass*z;
     }
   }
 }
 if(!map||!keep)throw Error('missing structure');
 return {joint,hardScale,hardTree,map,keep};
}
module.exports={roster,compile,fit,predictions};
