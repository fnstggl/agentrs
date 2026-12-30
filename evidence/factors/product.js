'use strict';
const V=require('../latent_lab/vm');
// Program state stores only each component's local class number. Joint
// outputs are frozen at lock. No practice labels or host implementation.
function compile(model,arm='live'){
 const nodes=[['input'],['constant',0]],initial=[];
 const add=(...args)=>nodes.push(args)-1;
 let address=1;
 model.modules.forEach(({d,table},j)=>{
  initial.push(0);
  const pos=add('combine',add('affine',add('read',j),6,0),0);
  const raw=add('gather',pos,table);
  add('write',j,raw);
  const value=j===model.modules.length-1?
   (arm==='cut'?1:arm==='sham'?add('combine',raw,1):raw):raw;
  address=add('combine',add('affine',address,d,0),value);
 });
 const out=add('gather',address,model.output);
 return JSON.stringify({initial,nodes,out});
}
function machine(model,invert=false){
 const size=model.output.length,dest=[],emit=[];
 for(let i=0;i<size;i++){
  const s=[];let a=i;
  for(let {d} of model.modules.slice().reverse()){s.unshift(a%d);a=Math.floor(a/d)}
  for(let x=0;x<6;x++){
   let j=0;
   model.modules.forEach(({d,table},k)=>{j=j*d+table[6*s[k]+x]});
   dest.push(j);emit.push(model.output[j]^Number(invert&&model.missing.includes(j)));
  }
 }
 return {size,dest,emit};
}
function hypotheses(models){
 const list=models.map(g=>machine(g));
 for(const m of models)if(m.missing.length)list.push(machine(m,true));
 return list;
}
function inspect(raw,data,questions){return questions.map(V.refit(raw,data).predict)}
module.exports={compile,machine,hypotheses,inspect};
