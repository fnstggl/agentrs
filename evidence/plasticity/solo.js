"use strict";
// Independent finite-state falsifier for the root-reopening regression.
// All eight instructions remain generic. The scratch language uses a new
// latent signal, six passthroughs and one operand of the new output.
function probeAudit(){
  function primitive(op,a,b) {
    switch(op){
      case 0:return Math.min(a,b);
      case 1:return Math.max(a,b);
      case 2:return Math.min(8,a+b);
      case 3:return Math.max(0,a-b);
      case 4:return Math.floor((a+b)/2);
      default:throw Error("operation");
    }
  }
  const terms=[];
  const wires=[0,1,2,3,4,13,18,19,20,21,22,23,24,25];
  for(let op=0;op<5;op++)for(let a of wires)for(let b of wires){
    if(op===3||a<=b)terms.push([op,a,b]);
  }
  const outputs=[];
  for(let op=0;op<5;op++)for(let b of [0,1,2,3,4,13,25]){
    outputs.push([op,5,b]);
    if(op===3)outputs.push([op,b,5]);
  }
  function step(program,state,x){
    let [p,h,r]=state;
    const v=[x,0,1,4,8,0,x,x,x,x,x,x,0,p,0,0,0,0,h,p,p,p,p,p,p,r];
    for(let [j,[op,a,b]] of [[5,program[0]],[12,program[1]]]){
      v[j]=primitive(op,v[a],v[b]);
    }
    return [x,v[5],v[12]];
  }
  function run(program,word){
    let state=[0,0,0];
    return word.map(x=>{state=step(program,state,x);return state[2]});
  }
  function target(s,x){return Math.max(0,Math.ceil((x-s)/2))}
  function observe(w){
    let s=0;
    return w.map(x=>s=target(s,x));
  }
  const words=[[4,4],[6,2],[1,7],[8,5]];
  const paid=words.map(w=>[w,observe(w)]);
  const compatible=[];
  let ticks=0;
  for(let root of outputs)for(let term of terms){
    const program=[term,root];
    if(paid.every(([w,y])=>{
      let state=[0,0,0];
      return w.every((x,i)=>{
        state=step(program,state,x);
        ticks++;
        return state[2]===y[i];
      });
    }))compatible.push(program);
  }
  // Compare two deterministic machines at every reachable state. A
  // mismatch returns its shortest witness. This is independent of the
  // learner's product search, and includes previous inputs and dead cells.
  function equivalent(g,h){
    let queue=[[[0,0,0],h?[0,0,0]:0,[]]], visited=new Set();
    for(let [a,b,w] of queue){
      let key=JSON.stringify([a,b]);
      if(visited.has(key))continue;
      visited.add(key);
      for(let i=0;i<9;i++){
        const s=step(g,a,i), t=h?step(h,b,i):target(b,i);
        if(s[2] !== (h?t[2]:t))return {mismatch:w.concat(i)};
        queue.push([s,t,w.concat(i)]);
      }
    }
    return {states:visited.size};
  }
  const proof=compatible.map(g=>equivalent(g,null));
  const pair=compatible.length===2 ? equivalent(...compatible):null;
  const selected=compatible[0];
  const score=[0,0];
  for(let i=0;i<6561;i++){
    let w=[1,9,81,729].map(n=>Math.floor(i/n)%9);
    let y=observe(w);
    if(run(selected,w).every((v,k)=>v===y[k]))score[0]++;
    if(w.every((x,k)=>step(selected,[0,0,0],x)[2]===y[k]))score[1]++;
  }
  return {paid,checked:outputs.length*terms.length,ticks,compatible,proof,pair,score};
}
if(typeof module!=="undefined" && module.exports){
  module.exports=probeAudit;
  if(require.main===module)console.log(JSON.stringify(probeAudit()));
}
