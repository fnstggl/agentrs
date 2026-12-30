'use strict';
// Portable algebra verifier. No database access. All operands are bits.
function verify(x,msg='check failed') { if (!x) throw new Error(msg); }
function lut(k,f) {
  let t=0;
  for(let j=0;j<2**k;j++) t+=Number(f(...Array.from({length:k},(_,i)=>j>>i&1)))<<j;
  return t;
}
function permutations(a) {
  if(!a.length) return [[]];
  return a.flatMap(i=>permutations(a.filter(j=>j!==i)).map(p=>[i,...p]));
}
function relevant(t,k) {
  for(let i=0;i<k;i++) {
    let use=false;
    for(let j=0;j<2**k;j++) if(((t>>j)^(t>>(j^(1<<i))))&1) use=true;
    if(!use) return false;
  }
  return true;
}
const gate=(u,a,b)=>(u>>(a+2*b))&1;
function factor(t) {
  let out=[];
  const ops=Array.from({length:16},(_,i)=>i).filter(i=>relevant(i,2));
  for (let p of permutations([0,1,2])) if(p[0]<p[1])
    for(let u of ops) for (let v of ops) {
      if(lut(3,(...x)=>gate(v,gate(u,x[p[0]],x[p[1]]),x[p[2]]))!==t) continue;
      const residual=q=>[gate(v,q,0),gate(v,q,1)].join('');
      if(residual(0)<residual(1)) out.push([u,v,p]);
    }
  return out;
}
function tree(rule,bits) {
  const [u,v,w,slot,p]=rule;
  let a=p.map(i=>bits[i]);
  a[slot]=gate(w,a[slot],a[3]);
  return gate(v,gate(u,a[0],a[1]),a[2]);
}
function compose(memory) {
  const rules=new Map();
  for(let [u,v] of memory) for(let w of new Set(memory.map(a=>a[0])))
    for(let slot=0;slot<3;slot++) for(let p of permutations([0,1,2,3])) {
      const r=[u,v,w,slot,p];
      const t=lut(4,(...x)=>tree(r,x));
      verify(relevant(t,4));
      if(!rules.has(t)) rules.set(t,r);
    }
  return rules;
}
function assay() {
  let n=0,covered=0,work=0;
  for(let t=0;t<256;t++) {
    if(!relevant(t,3))continue;
    n++;
    let signatures=new Set();
    for(let [u,v,p] of factor(t)){
      work++;
      verify(!signatures.has(p[2]));
      signatures.add(p[2]);
      verify(lut(3,(...z)=>gate(v,gate(u,z[p[0]],z[p[1]]),z[p[2]]))===t);
    }
    if(signatures.size)covered++;
  }
  const A=lut(3,(a,b,c)=>(a&b)|c);
  const B=lut(3,(a,b,c)=>(a|b)&c);
  let P=lut(4,(a,b,c,d)=>(a&b)|(c&d));
  let Q=lut(4,(a,b,c,d)=>(a|b)&(c|d));
  const forms=[A,B].map(t=>factor(t).map(r=>r.slice(0,2)));
  const controls=[[],...forms,forms.flat()];
  return {essential_tables:n,compressible:covered,verified:work,tests:controls.map(memory=>{
    let rules=compose(memory);
    return {memory,size:rules.size,overlap:rules.get(P)||null,dual:rules.get(Q)||null};
  })};
}

'use strict';
// Reproduce positive integer seed Random(seed).sample(range(...),k)
// for the synthetic panel sizes below. No sampled labels travel here.
function source(seed) {
  const a=new Uint32Array(624); a[0]=19650218;
  const mul=(x,c)=>Math.imul(x^(x>>>30),c);
  for(let i=1;i<624;i++)a[i]=mul(a[i-1],1812433253)+i;
  let i=1;
  for(let phase of [0,1])for(let j=0;j<624-phase;j++) {
    a[i]=(a[i]^mul(a[i-1],phase?1566083941:1664525))+(phase?-i:seed);
    if(++i>=624){a[0]=a[623];i=1;}
  }
  a[0]=0x80000000;
  let ptr=624;
  function draw(){
    if(ptr===624){
      for(let i=0;i<624;i++) {
        const t=(a[i]&0x80000000)|(a[(i+1)%624]&0x7fffffff);
        a[i]=a[(i+397)%624]^(t>>>1)^((t&1)?0x9908b0df:0);
      }
      ptr=0;
    }
    let y=a[ptr++];
    y^=y>>>11; y^=(y<<7)&0x9d2c5680; y^=(y<<15)&0xefc60000;
    return (y^(y>>>18))>>>0;
  }
  function pick(n) {
    let r;
    do {r=draw()>>>Math.clz32(n);}while(r>=n);
    return r;
  }
  function sample(n,k,offset=0) {
    const U=[];
    if(n<32) {
      const pool=Array.from({length:n},(_,i)=>i+offset);
      for(let i=0;i<k;i++) {
        let j=pick(n-i);
        U.push(pool[j]);pool[j]=pool[n-1-i];
      }
    } else {
      while(U.length<k) {
        let x=pick(n)+offset;
        if(!U.includes(x))U.push(x);
      }
    }
    return U;
  }
  return {pick,sample,draw};
}
function deck(seed,n) {
  const r=source(seed);
  return Array.from({length:n},()=>r.sample(4096,31));
}
function policy(seed,kind) {
  const r=source(seed);
  if(kind==='lesson') {
    const [A,B,C,D,E,F,G]=r.sample(12,7);
    const and1=r.pick(3)!==1,and2=r.pick(3)===0;
    function pre(i,j,k) {const z=and1?i&&j:i||j;return and2?z&&k:z||k;}
    return x=>{
      const bit=j=>x>>j&1;
      return bit(G)?pre(bit(A),bit(B),bit(C)):pre(bit(D),bit(E),bit(F));
    };
  }
  const [G,A,B,C,D,E,F]=r.sample(11,7,1);
  return x=>{
    const g=x>>G&1,a=x>>A&1,b=x>>B&1,c=x>>C&1,d=x>>D&1,e=x>>E&1,f=x>>F&1,h=x&1;
    switch(kind) {
      case 'keep':return h;
      case 'relabel':return 1-h;
      case 'fallback':return g?(h||b)*(1-c):d*(e||f);
      case 'override':return g?Number(h===b||!!c):Number(d!==(e&&f));
      case 'overlap':return g?(h&&a)||(c&&f):(d&&e)||(b&&f);
      case 'dual':return g?(h||a)&&(c||f):(d||e)&&(b||f);
      default:throw Error(kind);
    }
  };
}
function meter(seed,kind) {
  let calls=0;
  const actual=policy(seed,kind);
  return x=>{
    if(++calls>32 || x.length!==31 || new Set(x).size!==31 ||
        x.some(v=>!Number.isInteger(v)||v<0||v>=4096))throw Error('invalid query');
    return x.reduce((v,j)=>v+actual(j),0);
  };
}

'use strict';
// Joint search of all root placements. Index each branch by the exact
// vector of counts on the first six batches. Verify hits on the entire log.
function subsets(g,k,lo=0){
  if(k===0)return [[]];
  const a=[];
  for(let i=lo;i<=12-k;i++)if(i!==g)
    for(const s of subsets(g,k-1,i+1))a.push([i,...s]);
  return a;
}
function basic(k) {
  return Array.from({length:1<<(1<<k)},(_,t)=>t).filter(t=>relevant(t,k));
}
function indexOf(s,x){
  let i=0;
  for(let j=0;j<s.length;j++)i|=(x>>s[j]&1)<<j;
  return i;
}
function pred(m,x) {
  const i=(x>>m[0]&1)?3:1;
  return m[i+1]>>indexOf(m[i],x)&1;
}
function count(m,row) {
  let n=0;
  for(const x of row)n+=pred(m,x);
  return n;
}
function score(m,X,Y,n=0){
  for(let i=n;i<X.length;i++)if(count(m,X[i])!==Y[i])return false;
  return true;
}
function pool(X,Y,tables,work) {
  if(X.length!==Y.length||X.length<6)throw Error('invalid observations');
  let out=[];
  const signature=[1,32,1024,32768,1048576,33554432];
  const target=signature.reduce((a,w,i)=>a+w*Y[i],0);
  for(let g=0;g<12;g++) {
    const lhs=new Map(),rhs=[],branches=[];
    for(let [k,types] of tables) {
      let rows=types.map(t=>{
        let used=[];
        for(let j=0;j<1<<k;j++)if(t>>j&1)used.push(j);
        return used;
      });
      for(let s of subsets(g,k)){
        const freq=new Int32Array(2<<k);
        for(let i=0;i<6;i++){
          for(const x of X[i])freq[(x>>g&1)<<k|indexOf(s,x)]+=signature[i];
        }
        for(let j=0;j<types.length;j++) {
          const i=branches.length;
          branches.push([s,types[j]]);
          let a=0,b=0;
          for(const v of rows[j]){
            a+=freq[v];b+=freq[v+(1<<k)];
          }
          rhs.push(b);
          const past=lhs.get(a);
          if(past===undefined)lhs.set(a,i);
          else if(typeof past==='number')lhs.set(a,[past,i]);
          else past.push(i);
        }
      }
    }
    work.halves+=2*branches.length;
    work.pairSpace+=branches.length**2;
    function test(i,j) {
      work.checked++;
      const model=[g,...branches[i],...branches[j]];
      // Subtraction of packed counts may borrow across fields. Recheck
      // all six integers too, so no false positive survives.
      if(score(model,X,Y))out.push(model);
    }
    for(let j=0;j<rhs.length;j++){
      const group=lhs.get(target-rhs[j]);
      if(group===undefined)continue;
      if(typeof group==='number')test(group,j);
      else for(const i of group)test(i,j);
    }
  }
  work.kept+=out.length;
  return out;
}
const before=()=>[0,1,2,3].map(k=>[k,basic(k)]);
const bill=()=>({halves:0,pairSpace:0,checked:0,kept:0});
function reproduce(seed,kind) {
  const X=deck(seed+1011000,16);
  const Y=X.map(meter(seed,kind));
  const w=bill();
  const P=pool(X.slice(0,8),Y.slice(0,8),before(),w);
  const M=P.filter(m=>score(m,X,Y,8));
  const host=policy(seed,kind);
  const exact=M.filter(m=>{
    for(let x=0;x<4096;x++)if(pred(m,x)!==host(x))return false;
    return true;
  });
  return [seed,kind,P.length,M.length,exact.length];
}

'use strict';
function learn(first,n) {
  const memory=new Map(),history=[],work=bill();
  for(let s=first;s<first+n;s++){
    const X=deck(s+3201,16),Y=X.map(meter(s,'lesson'));
    const P=pool(X.slice(0,8),Y.slice(0,8),before(),work);
    const M=P.filter(m=>score(m,X,Y,8));
    const pieces=[];
    if(M.length===1)for(let j of [1,3]) {
      if(M[0][j].length===3) for(const [a,b,p] of factor(M[0][j+1])){
        memory.set(a*16+b,[a,b]);
        pieces.push([a,b,p]);
      }
    }
    history.push({seed:s,Y,first:P.length,fit:M,pieces});
  }
  return {memory:[...memory.values()],history,work};
}
function build(m,rules) {
  // Versioned program of bit extractions, local tables and a single routing edge.
  const nodes=[];
  const push=(...a)=>nodes.push(a)-1;
  function body(i) {
    const cols=m[i],t=m[i+1];
    if(cols.length<4) return push('table',t,...cols.map(j=>push('bit',j)));
    const [u,v,w,slot,p]=rules.get(t);
    const a=p.map(j=>push('bit',cols[j]));
    a[slot]=push('table',w,a[slot],a[3]);
    return push('table',v,push('table',u,a[0],a[1]),a[2]);
  }
  const lo=body(1),hi=body(3),where=push('bit',m[0]);
  const zero=push('table',0);
  push('route',where,lo,hi);
  return {version:1,nodes,zero};
}
function run(graph,x) {
  let z=[];
  for(const [op,j,...args] of graph.nodes) {
    if(op==='bit')z.push(x>>j&1);
    else if(op==='table'){
      let idx=0;
      for(let i=args.length-1;i>=0;i--)idx=idx*2+z[args[i]];
      z.push(j>>idx&1);
    }
    else if(op==='route')z.push(z[args[z[j]]]);
    else throw Error(op);
  }
  return z[z.length-1];
}
function fresh(program) {
  const graph=JSON.parse(JSON.stringify(program));
  verify(graph.version===1);
  return Array.from({length:4096},(_,x)=>run(graph,x));
}
function fit(surface,X,Y) {
  let best=Infinity,key=0;
  const counts=X.map(row=>row.reduce((s,i)=>s+surface[i],0));
  for(const head of [2,1,0,3]){
    let loss=0;
    for(let i=0;i<X.length;i++){
      const c=counts[i], pred=(head&1)*(31-c)+(head>>1)*c;
      loss+=(pred-Y[i])**2;
    }
    if(loss<best){best=loss;key=head;}
  }
  return {head:key,loss:best};
}
function post(surface,head){return surface.map(v=>head>>v&1);}
function composePilot(){
  const train=learn(800,8);
  let rules=compose(train.memory),results=[];
  for(let seed=330;seed<334;seed++)for(const kind of ['overlap','dual']){
    const X=deck(seed+1011000,16);
    const Y=X.map(meter(seed,kind));
    let bill1=bill();
    let P=pool(X.slice(0,8),Y.slice(0,8),[[4,[...rules.keys()]]],bill1);
    const M=P.filter(m=>score(m,X,Y,8));
    const graphs=M.map(m=>build(m,rules));
    const target=policy(seed,kind);
    const exact=graphs.filter((g,i)=>{
      const y=fresh(g);
      verify(y.every((z,x)=>pred(M[i],x)===z));
      return y.every((z,x)=>target(x)===z);
    });
    results.push({seed,kind,Y,prefix:P.length,survivors:M,exact:exact.length,work:bill1});
  }
  return {train,operations:rules.size,results};
}

function replayPilot(){
  let out=[];
  for(let s=330;s<334;s++) for(let name of ['keep','relabel','fallback','override','overlap'])
    out.push(reproduce(s,name).join(' '));
  return out.join('\n')+'\n';
}
if(typeof module!=='undefined'){
  module.exports={assay,verify,lut,compose,gate,factor,source,deck,policy,meter,bill,score,count,pred,pool,before,learn,build,run,fresh,fit,post,composePilot,replayPilot};
  if (require.main===module){
    const fs=require('node:fs'),saved=p=>fs.readFileSync(__dirname+'/'+p,'utf8');
    verify(replayPilot()===saved('observed.log'));
    verify(JSON.stringify(assay())===saved('algebra.json').trim());
    verify(JSON.stringify(composePilot(),null,1)===saved('composed.json').trim());
    console.log('Pilot matches');
  }
}
