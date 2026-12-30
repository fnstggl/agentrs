"use strict";
// A program is an array of triples in the eight-instruction stream VM.
// Split on the possible value of a missing expression, propagate the
// entire delayed state, and retain masks of edits still consistent.
function repairs(){
  const empty=()=>Array(13).fill(0);
  const P=(op,x,y)=>[Math.min(x,y),Math.max(x,y),Math.min(8,x+y),Math.max(0,x-y),Math.floor((x+y)/2)][op];
  const read=(s,v,i)=>i<13?v[i]:s[i-13];
  function segment(g,s,v,a,b){
    for(let j=a;j<b;j++){
      const [op,l,r]=g[j];
      v.push(P(op,read(s,v,l),read(s,v,r)));
    }
    return v;
  }
  function step(g,s,x){return segment(g,s,[x,0,1,4,8],0,8)}
  function run(g,w){
    let s=empty();
    return w.map(x=>{s=step(g,s,x);return s[12]});
  }
  function legal(g){
    if(g.length!==8||g.some(([k,a,b],i)=>!Number.isInteger(k)||k<0||k>4||
        [a,b].some(t=>!Number.isInteger(t)||t<0||t>=26||(t>=i+5&&t<13))))throw Error("invalid graph");
  }
  function grammar(site){
    let terms=[], wires=Array.from({length:site+5},(_,i)=>i).concat(13,18,19,20,21,22,23,24,25);
    for(let op=0;op<5;op++)for(let a of wires)for(let b of wires)
      if(op===3||a<=b)terms.push([op,a,b]);
    return terms;
  }
  function checkTape(tape){
    for(let [w,y] of tape)if(!w.length||w.length!==y.length||w.concat(y).some(x=>!Number.isInteger(x)||x<0||x>8))
      throw Error("bad receipt");
  }
  function solve(template,j,tape,bill,cap){
    legal(template);
    checkTape(tape);
    if(!Number.isInteger(j)||j<0||j>=8)throw Error("unknown expression");
    const terms=grammar(j), cache=new Map();
    let alive=(1n<<BigInt(terms.length))-1n;
    for(const [words,outputs] of tape){
      let states=new Map([["reset",[empty(),alive]]]);
      for(let i=0;i<words.length;i++){
        const next=new Map();
        for(let [s,allowed] of states.values()){
          const x=words[i],key=s.join(",")+"/"+x;
          if(!cache.has(key)){
            if(bill.tested+terms.length>cap)throw Error("unresolved: expression cap");
            bill.tested+=terms.length;
            const v=segment(template,s,[x,0,1,4,8],0,j);
            const masks=Array(9).fill(0n);
            for(let n=0;n<terms.length;n++){
              const [op,a,b]=terms[n];
              masks[P(op,read(s,v,a),read(s,v,b))]|=1n<<BigInt(n);
            }
            let groups=[];
            masks.forEach((m,h)=>{
              if(!m)return;
              bill.continuations++;
              groups.push([segment(template,s,v.concat(h),j+1,8),m]);
            });
            cache.set(key,groups);
          }
          for(const [u,mask] of cache.get(key)){
            let z=mask&allowed;
            if(!z||u[12]!==outputs[i])continue;
            const id=u.join(",");
            if(next.has(id))next.get(id)[1]|=z;
            else next.set(id,[u,z]);
          }
        }
        if(!next.size)return [];
        states=next;
      }
      alive=0n;
      for(let [s,m] of states.values())alive|=m;
    }
    let out=[];
    terms.forEach((a,n)=>{
      if(alive&(1n<<BigInt(n)))out.push(template.map((v,i)=>i===j?a:v));
    });
    return out;
  }
  function reopen(tape,bill,cap){
    const out=[];
    for(let op=0;op<5;op++)for(let b of [0,1,2,3,4,13,25]){
      for(let args of op===3?[[5,b],[b,5]]:[[5,b]]){
        const g=Array.from({length:7},()=>[2,0,1]).concat([[op,...args]]);
        out.push(...solve(g,0,tape,bill,cap));
      }
    }
    return out;
  }
  function propose(pool,horizon,cap=4096){
    if(!pool.length)throw Error("reopen empty class");
    if(pool.length===1)return {status:"single"};
    const queue=[[pool.map(empty),[]]],seen=new Set();
    let bounded=false;
    for(const [ss,prefix] of queue){
      const key=JSON.stringify(ss);
      if(seen.has(key))continue;
      seen.add(key);
      if(seen.size>cap)throw Error("unresolved: state cap");
      if(prefix.length>=horizon){bounded=true;continue}
      let splits=1,best=null;
      for(let x=0;x<9;x++){
        const ns=ss.map((s,i)=>step(pool[i],s,x)),w=prefix.concat(x);
        const kinds=new Set(ns.map(v=>v[12])).size;
        if(kinds>1&&kinds>=splits){splits=kinds;best=w}
        if(kinds===1)queue.push([ns,w]);
      }
      if(best)return {status:"buy",word:best,forecasts:pool.map(g=>run(g,best))};
    }
    return {status:bounded?"horizon":"equivalent"};
  }
  function exportD01(g,tape){
    legal(g);
    checkTape(tape);
    if(!tape.every(([w,y])=>run(g,w).every((v,j)=>v===y[j])))throw Error("contradiction");
    const nodes=[],e=(...row)=>nodes.push(row)-1;
    const v=[e("input"),...[0,1,4,8].map(x=>e("constant",x))];
    const used=[...new Set(g.flatMap(r=>r.slice(1)).filter(i=>i>=13))];
    const prev=new Map(used.map((x,i)=>[x,e("read",i)]));
    const get=i=>i<13?v[i]:prev.get(i);
    for(let [op,a,b] of g){
      const input=e("combine",e("affine",get(a),9,0),get(b));
      v.push(e("gather",input,Array.from({length:81},(_,i)=>P(op,Math.floor(i/9),i%9))));
    }
    used.forEach((x,i)=>e("write",i,v[x-13]));
    return {initial:used.map(()=>0),nodes,out:v[12]};
  }
  return {solve,grammar,propose,reopen,exportD01,run};
}
if(typeof module!=="undefined"&&module.exports)module.exports=repairs;
