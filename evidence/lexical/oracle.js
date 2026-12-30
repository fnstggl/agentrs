'use strict';
// Post-score only. Exact JSON number syntax on the restricted alphabet.
// No leading plus, leading zeros, missing fractional or exponent digits.
const {test}=require('./numeric'),{refit}=require('./preflight');
const accept=[2,3,5,8];
function step(q,x){
 const digit=x==='0'||x==='1';
 switch(q){
  case 0:case 1:return x==='-'&&!q?1:digit?2+(x==='1'):9;
  case 2:case 3:return q===3&&digit?3:x==='.'?4:x==='e'?6:9;
  case 4:case 5:return digit?5:q===5&&x==='e'?6:9;
  case 6:case 7:return digit?8:q===6&&'+-'.includes(x)?7:9;
  case 8:return digit?8:9;
  default:return 9;
 }
}
function* perms(s){
 if(!s){yield '';return}
 for(let x of s)for(let p of perms(s.replace(x,'')))yield x+p;
}
function parse(a,w){
 let q=0,y='';
 for(let c of w){q=step(q,a[c]);y+=+accept.includes(q)}
 return y;
}
function check(x){if(!x)throw Error('oracle mismatch')}
function certificate(){
 // Find short experiments separating every pair of true states by
 // nonempty continuations. Current output alone is not a valid test.
 const proofs=[];
 for(let i=0;i<10;i++)for(let j=0;j<i;j++){
  const q=[[i,j,'']],seen=new Set();let proof=null;
  while(q.length&&!proof){
   const [a,b,w]=q.shift();
   if(seen.has(a*10+b))continue;
   seen.add(a*10+b);
   for(let c of '01.-+e'){
    const u=step(a,c),v=step(b,c);
    if(accept.includes(u)!==accept.includes(v)){proof=w+c;break}
    q.push([u,v,w+c]);
   }
  }
  proofs.push([i,j,proof]);
 }
 return proofs;
}
function inspect(record){
 const {i,active}=record,{words,queries,answer}=test(i);
 const path=words.slice(0,8).concat(active.log.map(e=>e.w),words.slice(16));
 const traces=path.map(w=>[w,answer(w)]);
 const alphabet=[...perms('01.-+e')];
 const candidateCounts=[8,16,32].map(n=>alphabet.filter(a=>traces.slice(0,n).every(([w,y])=>parse(a,w)===y)).length);
 // Recover the particular alphabet in an external audit, never in search.
 const probes=['0','1','2','3','4','5'];
 for(let n=2;n<=5;n++){
  const shorter=probes.filter(w=>w.length===n-1);
  for(let w of shorter)for(let x=0;x<6;x++)probes.push(w+x);
 }
 const checked=new Map(probes.map(w=>[w,answer(w)]));
 const matching=alphabet.filter(a=>probes.every(w=>parse(a,w)===checked.get(w)));
 check(matching.length===1);
 const a=matching[0];
 for(let w of path.concat(queries))check(parse(a,w)===answer(w));
 const results=[];
 for(let n of [16,32]){
  const r=n===16?active.locked:active.revised,fit=refit(r.raw,traces.slice(0,n));
  const graph=JSON.parse(r.raw),[dest,emit]=graph.nodes.filter(n=>n[0]==='gather').map(n=>n[2]);
  const states=new Map(),paid=new Set();
  for(let w of path.slice(0,n)){
   let s=0,q=0,p='';
   for(let c of w){
    const key=6*s+(+c);
    paid.add(key);
    if(!states.has(s))states.set(s,new Map());
    states.get(s).set(q,p);
    s=dest[key];q=step(q,a[c]);p+=c;
   }
  }
  let first=null;
  const seen=new Set(),todo=[[0,0,'']];
  for(let [s,q,p] of todo){
   if(seen.has(s*10+q))continue;
   seen.add(s*10+q);
   for(let x=0;x<6;x++){
    const key=6*s+x,u=step(q,a[x]);
    if(fit.head[emit[key]]!==+accept.includes(u)&&!first)first=p+x;
    todo.push([dest[key],u,p+x]);
   }
  }
  check(first&&fit.answer(first)!==answer(first));
  let whole=0,bits=0;
  for(let w of queries){
   let s=0,y='';
   for(let x of w){const key=6*s+(+x);y+=fit.head[emit[key]];s=dest[key]}
   check(y===fit.answer(w));
   whole+=+(y===answer(w));
   for(let j=0;j<w.length;j++)bits+=+(y[j]===parse(a,w)[j]);
  }
  const grade=record.grades[n][n===16?'live':'revised'];
  check(grade[0]===whole&&grade[1]===bits);
  results.push({n,size:r.size,first,truth:answer(first),predicted:fit.answer(first),paidCells:paid.size,
    aliases:[...states].filter(([s,m])=>m.size>1).map(([s,m])=>[s,[...m]]),
    coldIdentical:r.raw===(n===16?record.base:record.fresh).cold.raw});
 }
 return {i,candidateCounts,results};
}
module.exports={inspect,certificate};
if(require.main===module)console.log(JSON.stringify({proof:certificate(),cases:[0,1,2,3].map(i=>inspect(require('./case'+i+'.json')))}));
