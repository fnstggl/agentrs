"use strict";
// Invert a composition to obtain noisy inequalities on its internal decisions.
// The investigator has only component fits and a series of input/output tables.
const P=require('./prior.cjs'), C=require('./carry.cjs'), R=require('./revision.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const sum=x=>x.reduce((s,v)=>s+v,0), dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
function value(c,a,b){
  return c[0]+a*(c[1]+b*c[3]+a*(c[4]+b*c[6]+a*c[8]))+b*(c[2]+b*(c[5]+a*c[7]+b*c[9]));
}
function options(t,x,ops){
  if(typeof t==='number')return [{v:x[t],cuts:[]}];
  const p=ops[t[0]],a=options(t[1],x,ops),b=options(t[2],x,ops),out=[];
  for(const l of a)for(const r of b){
    const c=l.cuts.concat(r.cuts);
    if(!p.split){out.push({v:value(p.left,l.v,r.v),cuts:c});continue}
    const [u,v,h]=p.split,d=u*l.v+v*r.v-h,z=v*l.v-u*r.v;
    for(const sign of [-1,1])
      out.push({v:value(sign===1?p.right:p.left,l.v,r.v),cuts:c.concat({z,d,sign})});
  }
  return out;
}
function phi(z,centers){
  return [.33,.33*z,.22*(z*z-.33),...centers.map(c=>.16*Math.exp(-.5*((z-c)/.29)**2))];
}
function boundary(law,z){
  const {w,centers}=law;
  let shift=w[0]*.33+w[1]*.33*z+w[2]*.22*(z*z-.33);
  for(let j=0;j<centers.length;j++)shift+=w[j+3]*.16*Math.exp(-.5*((z-centers[j])/.29)**2);
  return shift;
}
function execute(tree,x,ops,law){
  if(typeof tree==='number')return x[tree];
  const a=execute(tree[1],x,ops,law),b=execute(tree[2],x,ops,law),p=ops[tree[0]],s=p.split;
  const right=s && s[0]*a+s[1]*b-s[2]>boundary(law,s[1]*a-s[0]*b);
  return value(right?p.right:p.left,a,b);
}
function fit(z,y){
  const m=sum(z)/z.length,t=sum(y)/y.length;
  let v=.03,c=0,yy=0;
  for(let j=0;j<y.length;j++){
    v+=(z[j]-m)**2;c+=(z[j]-m)*(y[j]-t);yy+=(y[j]-t)**2;
  }
  return {a:c/v,b:t-c*m/v,loss:Math.max(0,yy-c*c/v)};
}
const zero={centers:[],w:[0,0,0]};
// Score complete paths so that the value at a parent is recomputed after
// any child changes. There is no observation of internal node decisions.
function invert(paths,y,law,counter){
  const penalty=paths.map(opts=>opts.map(o=>{
    let p=0;
    for(const c of o.cuts)p+=Math.log1p(Math.exp(Math.min(50,-c.sign*(c.d-boundary(law,c.z))/.16)));
    return p;
  }));
  const picks=(a,b,scale)=>paths.map((opts,j)=>{
    let i=0,min=Infinity;
    for(let k=0;k<opts.length;k++){
      const cost=penalty[j][k]+scale*(opts[k].v*a+b-y[j])**2;
      if(cost<min){i=k;min=cost}
    }
    return i;
  });
  let z,idx;
  const update=(a,b,scale)=>{
    idx=picks(a,b,scale);z=idx.map((k,j)=>paths[j][k].v);counter.fits++;
    return fit(z,y);
  };
  let best=null;
  // Both readout signs get the same opportunities. The third initialization
  // is the inherited computation, which need not be correct.
  const mean=sum(y)/y.length;
  for(const init of [0,-1,1]){
    let model=update(init,mean,init===0?0:12);
    for(const scale of [30,120,250])model=update(model.a,model.b,scale);
    const objective=model.loss+sum(idx.map((k,j)=>penalty[j][k]))*.004;
    if(!best||objective<best.objective)best={...model,objective,idx};
  }
  return best;
}
function decode(tables,y,law,counter){
  let best;
  for(let k=0;k<tables.length;k++){
    const model=invert(tables[k],y,law,counter);
    if(!best||best.objective>model.objective)best={...model,k};
  }
  const {idx,k,a,b}=best,cuts=[];
  for(let j=0;j<idx.length;j++){
    const opts=tables[k][j],o=opts[idx[j]];
    const err=(o.v*a+b-y[j])**2;
    for(let q=0;q<o.cuts.length;q++){
      let rival=Infinity;
      for(const t of opts)if(t.cuts[q].sign!==o.cuts[q].sign)
        rival=Math.min(rival,(t.v*a+b-y[j])**2);
      const weight=Math.max(0,Math.min(1,(rival-err)/.012))/(1+err/.016);
      if(weight>0)cuts.push({...o.cuts[q],weight});
    }
  }
  return {k,cuts,loss:best.loss};
}
function knots(cuts,limit=9){
  const centers=[];
  for(let l=0;l<limit;l++){
    let z=null,score=.035;
    for(const c of cuts){
      let dist=1;
      for(const v of centers)dist=Math.min(dist,Math.abs(c.z-v));
      const s=c.weight*dist/(1+(c.d/.55)**2);
      if(s>score){score=s;z=c.z}
    }
    if(z===null)break;
    centers.push(z);
  }
  return centers;
}
function cholesky(a){
  const n=a.length,L=seq(n,()=>new Float64Array(n));
  for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
    let v=a[i][j];
    for(let k=0;k<j;k++)v-=L[i][k]*L[j][k];
    L[i][j]=i===j?Math.sqrt(v):v/L[j][j];
  }
  return L;
}
function solve(L,g,both){
  const z=g.slice();
  if(both)for(let i=0;i<z.length;i++){
    for(let j=0;j<i;j++)z[i]-=L[i][j]*z[j];
    z[i]/=L[i][i];
  }
  for(let i=z.length-1;i>=0;i--){
    for(let j=i+1;j<z.length;j++)z[i]-=L[j][i]*z[j];
    z[i]/=L[i][i];
  }
  return z;
}
// Regularized logistic fit to inferred path constraints with Gaussian
// perturbations from the inverse local Hessian. No target graph is given.
function construct(cuts,limit=9){
  const centers=knots(cuts,limit),d=centers.length+3;
  const rows=cuts.map(c=>({x:phi(c.z,centers).map(v=>-c.sign*v/.028),b:c.sign*c.d/.028,w:c.weight}));
  const w=seq(d,()=>0);
  let L;
  for(let step=0;step<18;step++){
    const g=w.slice(),A=seq(d,i=>seq(d,j=>+(i===j)));
    for(const q of rows){
      const p=1/(1+Math.exp(q.b+dot(w,q.x)));
      for(let i=0;i<d;i++){
        const v=q.w*q.x[i]*p;
        g[i]-=v;
        for(let j=0;j<=i;j++)A[i][j]+=v*(1-p)*q.x[j];
      }
    }
    L=cholesky(A);
    const delta=solve(L,g,true);
    const damp=Math.max(1,Math.sqrt(dot(delta,delta))/.55);
    for(let i=0;i<d;i++)w[i]-=delta[i]/damp;
  }
  return {centers,w,L};
}
function learn(graph,ops,tasks,limit=9){
  const cache=tasks.map(h=>graph.map(t=>h.X.map(x=>options(t,x,ops))));
  const counter={fits:0},trace=[];
  let law=zero,cuts,first;
  for(let step=0;step<3;step++){
    const notes=tasks.map((h,j)=>decode(cache[j],h.y,law,counter));
    cuts=notes.flatMap(q=>q.cuts);law=construct(cuts,limit);if(!step)first=law;
    trace.push({ids:notes.map(z=>z.k),loss:notes.map(z=>z.loss),constraints:cuts.length,knots:law.centers.length});
  }
  return {law,first,trace,counter,cuts};
}
function sample(law,seed,K=81){
  const r=P.rng(seed);
  const normal=()=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
  return seq(K,i=>{
    const z=solve(law.L,seq(law.w.length,normal),false);
    return {centers:law.centers,w:law.w.map((v,j)=>v+(i ? .65 : 0)*z[j])};
  });
}
function read(graph,ops,laws,X,y){
  const G=graph.length,H=laws.length,m={G,H,N:G*H,graph,bank:laws};
  const Z=X.map(x=>{
    const col=new Float64Array(m.N);
    for(let k=0;k<m.N;k++)col[k]=execute(graph[k%G],x,ops,laws[Math.floor(k/G)]);
    return col;
  });
  return P.draws(m,P.fit(m,Z,y,P.uniform(H)),16).map(v=>({tree:v.tree,ops,law:v.ops}));
}
function deploy(art,X,y,query){
  const pred=new Float64Array(query.length);
  for(const {tree,ops,law} of art){
    const run=x=>execute(tree,x,ops,law);
    const {a,b}=fit(X.map(run),y);
    for(let j=0;j<query.length;j++)pred[j]+=(a*run(query[j])+b)/art.length;
  }
  return pred;
}
function score(art,X,y,h){
  const pred=deploy(JSON.parse(JSON.stringify(art)),X,y,h.query);
  return P.avg(h.truth.map((v,i)=>(v-pred[i])**2));
}
function env(i,shape){
  const a=R.histories(i),L=P.language(a.ops,3),D=P.language(a.ops,4);
  const r=P.rng(56131+13*i),shift=()=> (.14+.27*r())*(r()<.5?1:-1);
  const ops=P.move(a.env.law,shift(),shift()),delta=(.25+.25*r())*(r()<.5?-1:1);
  const tasks=seq(4,k=>C.host(6617100+17*i+k,L,ops,shape,delta));
  const h=C.host(881733+23*i,D,ops,shape,delta);
  return {tasks:tasks.map(({X,y})=>({X,y})),h,L:L.graph,D:D.graph,ops:a.ops};
}
function pilot(i,shape){
  const start=Date.now(),{tasks,h,L,D,ops}=env(i,shape);
  const {law,trace}=learn(L,ops,tasks),bank=sample(law,81821+i);
  const rows=[8,12,32].map(n=>{
    const X=h.X.slice(0,n),y=h.y.slice(0,n);
    const set=read(D,ops,bank,X,y);
    return {n,loss:score(set,X,y,h),trees:set.map(v=>D.indexOf(v.tree))};
  });
  return {i,shape,trace,rows,ms:Date.now()-start};
}
module.exports={options,execute,fit,invert,decode,construct,learn,sample,read,deploy,score,env,pilot,boundary};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(pilot(+i,'bend')));
