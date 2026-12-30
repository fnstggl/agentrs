"use strict";
function verifyPatch(repairs,solo){
  const {solve,grammar,propose,reopen,exportD01,run}=repairs();
  const assert=v=>{if(!v)throw Error("failed proof check")};
  function fresh(g,w){
    let s=g.initial.slice(),out=[];
    for(let x of w){
      let v=[],next=s.slice();
      for(const [op,a,b,c] of g.nodes){
        switch(op){
          case "input":v.push(x);break;
          case "read":v.push(s[a]);break;
          case "write":next[a]=v[b];v.push(null);break;
          case "constant":v.push(a);break;
          case "affine":v.push(v[a]*b+c);break;
          case "combine":v.push(v[a]+v[b]);break;
          case "gather":v.push(b[v[a]]);break;
          default:throw Error("opcode");
        }
      }
      out.push(v[g.out]);
      s=next;
    }
    return out;
  }
  const scalar=w=>{
    let a=0;
    return w.map(x=>a=Math.max(0,Math.ceil((x-a)/2)));
  };
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  let bill={tested:0,continuations:0};
  const checked=solo();
  const {paid}=checked;
  const scratch=reopen(paid,bill,2000000);
  assert(same(scratch.map(g=>[g[0],g[7]]),checked.compatible));
  const initial=[[[4,4],[2,1]]];
  let live=reopen(initial,bill,2000000);
  const count=live.length, purchases=[];
  for(let n=0;n<4;n++){
    const offer=propose(live,2);
    if(offer.status!=="buy")break;
    const reply=scalar(offer.word);
    live=live.filter((g,i)=>same(offer.forecasts[i],reply));
    purchases.push([offer.word,reply,live.length]);
    initial.push([offer.word,reply]);
  }
  const outcome=propose(live,2);
  assert(live.length>0);
  const program=exportD01(live[0],initial);
  let exact=0;
  for(let i=0;i<6561;i++){
    const w=[1,9,81,729].map(n=>Math.floor(i/n)%9);
    if(same(fresh(program,w),scalar(w)))exact++;
  }
  let seed=31;
  const draw=n=>(seed=(Math.imul(seed,1664525)+1013904223)>>>0)%n;
  let memberships=0;
  for(let j=0;j<8;j++){
    const g=Array.from({length:8},(_,k)=>[draw(5),draw(5+k),13+draw(13)]);
    const w=Array.from({length:6},()=>draw(9));
    const y=run(g,w);
    const opts=solve(g,j,[[w,y]],bill,2000000);
    const brute=grammar(j).map(t=>g.map((v,i)=>i===j?t:v)).filter(t=>same(run(t,w),y));
    assert(same(opts,brute));
    memberships+=grammar(j).length;
  }
  return {direct:checked.checked,compatible:scratch.length,count,purchases,
    remaining:live.length,status:outcome.status,exact,total:6561,bill,memberships,program};
}
if(typeof module!=="undefined"&&module.exports){
  module.exports=verifyPatch;
  if(require.main===module)console.log(JSON.stringify(verifyPatch(require("./partial.js"),require("./solo.js"))));
}
