"use strict";
// Transfer an executable decision boundary or just its inferred complexity.
const P=require('./prior.cjs'), F=require('./focus.cjs'), R=require('./revision.cjs'), B=require('./bend.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const sum=a=>a.reduce((x,y)=>x+y,0);
function host(seed,D,ops,shape,delta){
  const r=P.rng(seed),noise=()=>.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
  const uses=t=>typeof t!=='number'&&(t[0]===1||uses(t[1])||uses(t[2]));
  const list=D.graph.filter(uses),tree=list[Math.floor(r()*list.length)];
  const gain=(r()<.5?-1:1)*(.7+.7*r()),bias=r()-.5;
  function run(t,x){
    if(typeof t==='number')return x[t];
    const a=run(t[1],x),b=run(t[2],x),op=ops[t[0]];
    if(!op.split||shape==='straight')return P.run([t[0],0,1],ops,[a,b]);
    const [u,v,c]=op.split,z=v*a-u*b;
    const shift=shape==='bend'?delta*(z*z-1/3):delta*.56*Math.sin(4.5*z);
    return P.run([0,0,1],[{...op,split:[u,v,c+shift]}],[a,b]);
  }
  const X=seq(32,()=>seq(4,()=>2*r()-1)),y=X.map(x=>gain*run(tree,x)+bias+noise());
  const query=seq(96,()=>seq(4,()=>2*r()-1)),truth=query.map(x=>gain*run(tree,x)+bias+noise());
  return {X,y,query,truth};
}
function family(D,seed){
  const {bank}=F.grid(D,P.uniform(81),true);
  const r=P.rng(seed);
  const other=bank.map(o=>{
    const q=seq(3,()=>.9*(r()-.5));
    return o.map(t=>t.split?{...t,split:t.split.concat(q)}:t);
  });
  return bank.concat(other);
}
function shortlist(D,bank,X,y) {
  const ids=F.screen(D,P.compile(D,X),y).top;
  const m={bank,graph:ids.map(i=>D.graph[i]),H:bank.length,G:16,N:bank.length*16};
  const Z=X.map(x=>{
    const z=new Float64Array(m.N);
    for(let j=0;j<m.N;j++)z[j]=B.compute(m.graph[j%16],bank[Math.floor(j/16)],x);
    return z;
  });
  return {m,state:P.fit(m,Z,y,P.uniform(m.H))};
}
// Evidence from all plausible readouts and local wirings. Floors prevent
// a single early contradiction from deleting a representation forever.
function update(p,base){
  const post=p.map((x,i)=>x*base[i]);
  const norm=sum(post);
  if(!(norm>0))throw Error('zero mass');
  return P.mix(post.map(v=>v/norm),.08);
}
function coarse(p){
  const n=p.length/2,s=sum(p.slice(n));
  return p.map((_,j)=>(j>=n?s:1-s)/n);
}
function cell(p){
  const out=p.slice();
  for(let j=1296;j<p.length;j+=16)out.fill(sum(p.slice(j,j+16))/16,j,j+16);
  return out;
}
function train(L,bank,experiences){
  let p=P.uniform(bank.length),same=p;
  const trace=[];
  for(let i=0;i<experiences.length;i++){
    const h=experiences[i],{m,state}=shortlist(L,bank,h.X,h.y);
    const set=P.exportSet(m,{...state,marginal:update(p,state.base)});
    p=update(p,state.base);
    if(!i)for(let k=0;k<experiences.length;k++)same=update(same,state.base);
    trace.push({curved:sum(p.slice(m.H/2)),effective:1/sum(p.map(x=>x*x)),
      unique:new Set(set.map(z=>z.tree)).size});
  }
  return {p,same,trace};
}
function evaluate(D,bank,h,n,arms){
  const X=h.X.slice(0,n),y=h.y.slice(0,n),{m,state}=shortlist(D,bank,X,y);
  const decisions={};
  for(const [k,p] of Object.entries(arms)){
    const v=p.map((x,i)=>x*state.base[i]),t=sum(v);
    // Retain a positive mass even for the nearly straight reference.
    if(!(t>0))throw Error(k+' norm');
    const marginal=v.map(x=>x/t);
    decisions[k]={set:P.exportSet(m,{...state,marginal}),prob:sum(marginal.slice(m.H/2))};
  }
  const out={};
  for(const [k,d] of Object.entries(decisions)){
    const obj=JSON.parse(JSON.stringify(d.set));
    out[k]=[B.grade(obj,X,y,h),d.prob,obj.filter(z=>z.ops[1].split?.length>3).length];
  }
  return out;
}
function panel(i){
  const start=Date.now(),a=R.histories(i),L=P.language(a.ops,3),D=P.language(a.ops,4);
  const r=P.rng(56131+13*i),shift=()=> (.14+.27*r())*(r()<.5?1:-1);
  const ops=P.move(a.env.law,shift(),shift()),delta=(.25+.25*r())*(r()<.5?-1:1);
  const bank=family(D,21819+31*i),names=['straight','bend','ripple'];
  const students=names.map(shape=>{
    const tasks=seq(4,k=>host(6617100+17*i+k,L,ops,shape,delta));
    return train(L,bank,tasks);
  });
  const tests=names.map((shape,j)=>{
    const {p,same}=students[j],wrong=students[j===0?1:0].p;
    const plain=P.uniform(bank.length);
    const arms={live:p,cell:cell(p),type:coarse(p),replay:same,none:plain,wrong,
      straight:plain.map((x,k)=>x*(k<bank.length/2?1.999:.001))};
    const h=host(881733+23*i,D,ops,shape,delta);
    return [8,12,32].map(n=>evaluate(D,bank,h,n,arms));
  });
  return {i,tests,trace:students.map(s=>s.trace),ms:Date.now()-start};
}
module.exports={panel,shortlist,train,evaluate,host,family,coarse,cell,update};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(panel(+id)));
