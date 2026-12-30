'use strict';
// Minimal D01 subset. One action delay, one bit per discovered dependency.
function compile(model){
 const nodes=[],initial=[6];
 function put(...xs){nodes.push(xs);return nodes.length-1}
 const x=put('input'),prev=put('read',0),six=put('affine',prev,6,0);
 const key=put('combine',six,x);
 let out=put('gather',key,model.bases.slice());
 put('write',0,x);
 for(let [k,v] of model.edits){
  let i=initial.length;
  initial.push(0);
  let s=put('read',i),at=put('combine',put('affine',s,7,0),prev);
  let address=[];
  for(let b=0;b<2;b++)for(let j=0;j<7;j++)address.push(j===6?b:((v>>>(1+j*2+b))&1));
  put('write',i,put('gather',at,address));
  out=put('select',put('compare',key,put('constant',k)),put('gather',s,[v&1,1-(v&1)]),out);
 }
 if(nodes.length>256||initial.length>32)throw Error('D01 cap');
 return JSON.stringify({initial,nodes,out});
}
function runner(raw){
 let {initial,nodes,out}=JSON.parse(raw);
 return w=>{
  let cells=initial.slice(),v=[],bits='';
  for(let ch of w){
   let next=cells.slice();
   for(let i=0;i<nodes.length;i++){
    let [name,a,b,c]=nodes[i];
    switch(name){
     case 'input':v[i]=+ch;break;
     case 'read':v[i]=cells[a];break;
     case 'affine':v[i]=v[a]*b+c;break;
     case 'constant':v[i]=a;break;
     case 'combine':v[i]=v[a]+v[b];break;
     case 'compare':v[i]=v[a]===v[b];break;
     case 'select':v[i]=v[a]?v[b]:v[c];break;
     case 'gather':v[i]=b[v[a]];break;
     case 'write':next[a]=v[b];v[i]=0;break;
     default:throw Error('op');
    }
    if(typeof v[i]!=='boolean'&&!Number.isSafeInteger(v[i]))throw Error('invalid node');
   }
   cells=next;
   bits+=v[out];
  }
  return bits;
 };
}
function refit(raw,rows){
 const predict=runner(raw);
 let counts=[[0,0],[0,0]];
 for(let [w,y] of rows){
  const f=predict(w);
  for(let i=0;i<w.length;i++)counts[+f[i]][+y[i]]++;
 }
 const head=counts.map(([a,b])=>+(a<b));
 return {counts,head,predict:w=>[...predict(w)].map(b=>head[+b]).join('')};
}
module.exports={compile,runner,refit};
