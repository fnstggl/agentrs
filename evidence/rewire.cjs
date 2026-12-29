'use strict';
// Reopen assignments in a committed computation. Only supplied operations,
// an estimated tree and paid observations are visible in this module.
const E=require('./motif_engine.cjs'),C=require('./exceptions.cjs');
function mutate(tree){
 const nodes=[];
 function walk(t,key){
   nodes.push([key,t]);
   if(typeof t!=='number'){walk(t[1],key+'L');walk(t[2],key+'R')}
 }
 walk(tree,'');
 function replace(t,key,edits){
   if(Object.hasOwn(edits,key))return edits[key];
   if(typeof t==='number')return t;
   return [t[0],replace(t[1],key+'L',edits),replace(t[2],key+'R',edits)];
 }
 const out=[tree],seen=new Set([JSON.stringify(tree)]);
 function add(edits){
    const q=replace(tree,'',edits),id=JSON.stringify(q);
    if(!seen.has(id)){seen.add(id);out.push(q)}
 }
 for(const [a,t] of nodes){
   if(typeof t==='number')for(let i=t%4;i<12;i+=4)add({[a]:i});
   else add({[a]:[1-t[0],t[1],t[2]]});
   for(const [b,u] of nodes)if(b>a&&!b.startsWith(a))add({[a]:u,[b]:t});
 }
 return out;
}
function addlog(a,b){
 if(a<b)return addlog(b,a);
 return a+Math.log1p(Math.exp(b-a));
}
function compare(tree,smooth,models,X,y){
 const options=mutate(tree);
 const score=options.map(t=>{
   let total=-Infinity;
   for(const op of [models.original,models.full]){
      const z=X.map(x=>E.run({tree:t,ops:[smooth,op]},null,0,x));
      C.state(z,y,0,(_,__,log)=>{total=addlog(total,log)});
   }
   return total;
 });
 const k=score.indexOf(Math.max(...score));
 const logRatio=score[k]-score[0]-Math.log(options.length-1);
 const picked=logRatio>Math.log(32)?k:0;
 return {tree:options[picked],best:options[k],logRatio,changed:!!picked,count:options.length};
}
module.exports={mutate,compare};
