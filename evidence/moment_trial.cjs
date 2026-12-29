'use strict';
// Execute the learned nonlinear gate inside the temporal program, including
// all forecasts, experiment choices and the final cold readout.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),M=require('./moment.cjs'),I=require('./inverse.cjs');
const L=require('./moment_train.cjs'),H=require('./curve_host.cjs'),R=require('./revision.cjs');
const {ar}=T;
function evalNode(p,x,y){
  let c=p.left;
  if(p.split){
    const [u,v,h]=p.split;
    let t=h;
    if(p.m){
      const z=Math.max(-1.06,Math.min(1.06,v*x-u*y));
      let a=1,b=z;t+=p.m[0]+p.m[1]*b;
      for(let j=2;j<p.m.length;j++){const q=2*z*b-a;t+=p.m[j]*q;a=b;b=q}
    }
    if(u*x+v*y>t)c=p.right;
  }
  return c[0]+x*(c[1]+y*c[3]+x*(c[4]+y*c[6]+x*c[8]))+y*(c[2]+y*(c[5]+x*c[7]+y*c[9]));
}
function exec(t,ops,x){
  if(typeof t==='number')return x[t];
  return evalNode(ops[t[0]],exec(t[1],ops,x),exec(t[2],ops,x));
}
function compile(ops,p){
  const graph=P.language(ops,4).graph,G=graph.length;
  const bank=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3)),lang={bank,graph,G,H:81,N:G*81};
  const graphId=new Map(graph.map((g,j)=>[g,j]));
  // Compile common subexpressions once per history.
  const id=new Map(),nodes=[];
  function visit(t){
    if(typeof t==='number')return t;
    const a=visit(t[1]),b=visit(t[2]),key=t[0]+' '+a+' '+b;
    if(!id.has(key)){id.set(key,12+nodes.length);nodes.push([t[0],a,b])}
    return id.get(key);
  }
  const roots=bank.flatMap(l=>graph.map(t=>visit(T.bind(t,l))));
  const cols=p.X.concat(p.offers).map(v=>{
    const vals=new Float64Array(12+nodes.length);vals.set(v);
    for(let i=0;i<nodes.length;i++){
      const [j,a,b]=nodes[i];vals[12+i]=evalNode(ops[j],vals[a],vals[b]);
    }
    const c=new Float64Array(roots.length);
    for(let i=0;i<roots.length;i++)c[i]=vals[roots[i]];
    return c;
  });
  return (idx,y)=>{
    const s=P.fit(lang,idx.map(i=>cols[i]),y,P.uniform(81)),draws=P.draws(lang,s,64);
    const programs=P.draws(lang,s,16).map(d=>({tree:T.bind(d.tree,d.ops),ops}));
    const forecast=j=>draws.map(v=>v.a*cols[8+j][G*v.h+graphId.get(v.tree)]+v.b);
    return {forecast,programs,peak:Math.max(...s.marginal)};
  };
}
function deploy(q,X,y,query){
  const {tree,ops}=JSON.parse(JSON.stringify(q)),run=x=>exec(tree,ops,x);
  const {a,b}=I.fit(X.map(run),y);
  return query.map(x=>a*run(x)+b);
}
function choose(programs,X,y,offers){
  const V=programs.map(q=>deploy(q,X,y,offers)),mu=offers.map((_,j)=>P.avg(V.map(v=>v[j])));
  const losses=V.map(v=>P.avg(v.map((x,j)=>(x-mu[j])**2)));
  return programs[losses.indexOf(Math.min(...losses))];
}
function panel(i,shape){
  const start=Date.now(),teacher=H.teacher(i,shape);
  const {public:p,twins}=teacher.scenario();
  const model=L.choices(teacher.channel(1),require('./moment_memory.json').prior);
  const a=R.surface(teacher.channel(0).rows).p;
  const X=p.X.concat(p.offers),out={};
  const r=P.rng(14700+171*i),test=ar(1024,()=>[2*r()-1,2*r()-1]);
  let common;
  for(const [k,b] of Object.entries(model)){
    const ops=[a,b],read=compile(ops,p),orders=[];
    out[k]=twins.map(w=>{
      function run(forced=null){
        const v=T.play(p,read,j=>w.replies[j],'info',forced);
        const x=v.ids.map(j=>X[j]),q=choose(v.art,x,v.y,p.offers);
        const grade=(x,y)=>P.avg(deploy(q,x,y,w.query).map((z,j)=>(z-w.truth[j])**2));
        return {tree:q.tree,trace:v.trace,loss:[grade(x,v.y),grade(X,p.y.concat(w.replies))]};
      }
      const own=run(),fixed=common?run(common[orders.length]):own;
      orders.push(own.trace.map(s=>s[0]));
      return {own,fixed};
    });
    if(!common)common=orders;
  }
  const q=teacher.channel(1).query;
  const errors=Object.fromEntries(Object.entries(model).map(([k,m])=>[k,P.avg(test.map(x=>(M.apply(m,...x)-q(x))**2))]));
  return {i,shape,out,errors,lag:twins.map(w=>w.lag),ms:Date.now()-start};
}
module.exports={panel,compile,evalNode,deploy};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i,+i%2?'wave':'arc')));
