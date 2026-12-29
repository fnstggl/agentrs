"use strict";
const P=require('./prior.cjs'), F=require('./focus.cjs'),R=require('./revision.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const sum=a=>a.reduce((s,x)=>s+x,0);
const vec=r=>seq(4,()=>2*r()-1);

// This host changes the actual decision surface. No curved threshold is
// available in the investigator's language. The two conditions share draws.
function host(i,D,warped){
  const rand=P.rng(120511+371*i);
  const delta=()=> (.14+.27*rand())*(rand()<.5?1:-1);
  const ops=P.move(R.histories(i).env.law,delta(),delta());
  const r=P.rng(89042+13*i),noise=()=>.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
  const uses=t=>typeof t!=='number'&&(t[0]===1||uses(t[1])||uses(t[2]));
  const choices=D.graph.filter(uses);
  const tree=choices[Math.floor(r()*choices.length)];
  const gain=(r()<.5?-1:1)*(.7+.7*r()), bias=r()-.5,curve=(r()<.5?-1:1)*.38;
  function f(t,x){
    if(typeof t==='number')return x[t];
    const a=f(t[1],x),b=f(t[2],x),op=ops[t[0]];
    if(!op.split||!warped)return P.run([t[0],0,1],ops,[a,b]);
    const [u,v,c]=op.split;
    const shift=curve*((v*a-u*b)**2-1/3);
    return P.run([0,0,1],[{...op,split:[u,v,c+shift]}],[a,b]);
  }
  const answer=x=>gain*f(tree,x)+bias;
  const X=seq(8,()=>vec(r)), y=X.map(x=>answer(x)+noise());
  const more=seq(20,()=>vec(r)),extra=more.map(x=>answer(x)+noise());
  const query=seq(96,()=>vec(r)),truth=query.map(x=>answer(x)+noise());
  const err=seq(4,noise);
  function open(){
    let n=0;
    return x=>{
      if(x.length!==4||!x.every(v=>Number.isFinite(v)&&Math.abs(v)<=1)||n===4)throw Error('budget');
      return answer(x)+err[n++];
    };
  }
  return {X,y,query,truth,more,extra,open};
}

// The graph shortlist can change after each observation. Cache coarse
// feature columns and reuse dense columns only when the tree stays alive.
function reader(D,p){
  const {bank,p:w}=F.grid(D,p,true),Z=[],dense=new Map();
  return (X,y)=>{
    while(Z.length<y.length)Z.push(P.compile(D,[X[Z.length]])[0]);
    const ids=F.screen(D,Z,y).top;
    const short={bank,graph:ids.map(i=>D.graph[i]),G:16,H:bank.length,N:16*bank.length};
    const V=X.map(()=>new Float64Array(short.N));
    let count=0;
    for(let j=0;j<16;j++){
      const id=ids[j],tree=D.graph[id];
      if(!dense.has(id))dense.set(id,[]);
      const A=dense.get(id);
      while(A.length<y.length){
        const x=X[A.length];A.push(Float64Array.from(bank,ops=>P.run(tree,ops,x)));count+=bank.length;
      }
      for(let l=0;l<y.length;l++)for(let h=0;h<bank.length;h++)V[l][h*16+j]=A[l][h];
    }
    const fine=P.fit(short,V,y,w);
    return {set:P.exportSet(short,fine),fine:P.draws(short,fine,64),
      coarse:P.draws(D,P.fit(D,Z,y,p),64),count};
  };
}
function estimates(draw,x){
  const y=draw.map(m=>m.a*P.run(m.tree,m.ops,x)+m.b);
  const mu=sum(y)/draw.length;
  const z=y.map(v=>v-mu);
  return {mu,z,variance:sum(z.map(v=>v*v))/z.length};
}
function question(draw,menu,anchors,mode){
  const target=anchors.map(x=>estimates(draw,x).z);
  let best=null;
  for(let k=0;k<menu.length;k++){
    const {mu,z,variance}=estimates(draw,menu[k]);
    let total=0;
    for(const q of target){
      let v=0;
      for(let j=0;j<z.length;j++)v+=z[j]*q[j];
      total+=(v/z.length)**2;
    }
    const projected=total/target.length/(variance+.001);
    const merit=mode==='random'?-k:mode==='project'?projected:variance;
    if(!best||best.merit<merit)best={k,mu,variance,projected,merit};
  }
  return best;
}
function play(D,p,X0,y0,buy,seed,mode,mask=false){
  const read=reader(D,p),X=X0.slice(),y=y0.slice(),r=P.rng(seed);
  const anchors=seq(96,()=>vec(r)),trace=[];
  let before,after,count=0;
  for(let step=0;step<=4;step++){
    const s=read(X,y);count+=s.count;
    if(!step)before=s.set;
    if(step===4){after=s.set;break}
    const pool=seq(96,()=>vec(r));
    const a=question(mode==='coarse'?s.coarse:s.fine,pool,anchors,mode);
    const x=pool[a.k],reply=buy(x);
    X.push(x);
    // Masking tests feedback to the question chooser only. Reconstruct
    // the final deployment on true measurements for every arm.
    y.push(mask?a.mu:reply);trace.push({...a,x,reply});
    if(step===3&&mask)for(let j=0;j<4;j++)y[8+j]=trace[j].reply;
  }
  return {X,y,before,after,trace,count};
}
function panel(i){
  const start=Date.now(),{D,p,trace}=F.priorState(i);
  const tests=[false,true].map(warped=>{
    const h=host(i,D,warped),out={};
    for(const mode of ['project','variance','coarse','random','masked']){
      const t=Date.now();
      const a=play(D,p,h.X,h.y,h.open(),63173+67*i,mode==='masked'?'project':mode,mode==='masked');
      const eight=P.score(a.before,h.X,h.y,h),twelve=P.score(a.after,a.X,a.y,h);
      const locked=P.score(a.before,a.X,a.y,h);
      const b=reader(D,p)(a.X.concat(h.more),a.y.concat(h.extra));
      const end=P.score(b.set,a.X.concat(h.more),a.y.concat(h.extra),h);
      out[mode]={eight,twelve,locked,end,trace:a.trace,ms:Date.now()-t,features:a.count+b.count};
    }
    return out;
  });
  return {i,trace,tests,ms:Date.now()-start};
}
module.exports={reader,estimates,question,play,panel,host};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(panel(+id)));
