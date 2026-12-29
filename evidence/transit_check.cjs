'use strict';
const M=require('./moment.cjs'),F=require('./transit_panel.cjs'),C=require('./clean_read.cjs'),
  fs=require('node:fs'),P=require('./prior.cjs'),T=require('./temporal.cjs'),B=require('./paths.cjs'),
  R=require('./reliable.cjs'),A=require('./alternatives.cjs');
const U=require('./transit.cjs'),W=require('./tied.cjs'),E=require('./clean_exam.cjs');
function oracle(i,g){
 const law=W.world(i).law,r=P.rng(477619+71*i),a=.48*r()-.65,b=.48*r()+.17,sign=r()<.5?-1:1;
 function run(t,x){
   if(Number.isInteger(t))return x[t];
   const l=run(t[1],x),m=run(t[2],x),q=law[t[0]];
   let c=q.left;
   if(q.split){
     const [u,v,h]=q.split,z=v*l-u*m;
     if(l*u+m*v-h>sign*(.36*Math.abs(z-a)-.45*Math.abs(z-b)-.02))c=q.right;
   }
   return P.run([0,0,1],[{left:c}],[l,m]);
 }
 return E.direct(i,(_,x)=>run(g,x)).twins[0];
}
const equal=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error('identity')};
function check(h){
  const group=F.indices(h.id);
  equal(h.past.map(v=>v.i).concat(h.target),group.map(q=>q.i));
  if(new Set(group.map(q=>JSON.stringify(q.g))).size!==9)throw Error('repeated tree');
  let tests=0,max=0;
  const eq=(a,b)=>{if(!(Math.abs(a-b)<1e-8))throw Error('value '+h.id+' '+a+' '+b);tests++;max=Math.max(max,Math.abs(a-b))};
  const lag=F.clock(h.id);
  const shape=t=>typeof t==='number'?'*':'('+shape(t[1])+shape(t[2])+')';
  if(group.slice(0,8).some(v=>shape(v.g)===shape(group[8].g)))throw Error('same shape');
  const paths=group.slice(0,8).flatMap(v=>U.paths(v.g).map(p=>p.join('')));
  const newPaths=U.paths(group[8].g).filter(x=>!paths.includes(x.join(''))).length;
  const sample=h.searches.all.models;
  if(sample.length!==64)throw Error('models');
  const mem=U.distribution(sample),data=U.read(h.past.map(v=>v.tree));
  for(const m of sample)if(m.length!==13||m.some(v=>![0,1,2].includes(v))||
      data.filter(d=>U.run(m,d.path)!==d.y).length<h.searches.all.low)throw Error('search');
  const right=group.slice(0,8).filter((v,j)=>C.lag(h.past[j].tree).join()===lag(v.g).join()).length;
  // Rebuild one donor per history and check its receipts with the earlier scorer.
  const j=h.id%8,a=F.environment(h.id,j),v=h.past[j];
  equal(a.linked.w.lag,lag(group[j].g));
  const old=R.build(a.ops,a.linked.p).read([]);
  const q=T.play(a.linked.p,old,i=>a.linked.w.replies[i],'info',v.trace.map(t=>t[0]));

  q.trace.forEach((t,j)=>eq(t[3],v.trace[j][3]));
  const played=B.compiler(a.linked.p,a.ops).solve(B.memory([],'empty'))(i=>a.linked.w.replies[i]);
  equal(played.trees[4],v.tree);equal(played.trace,v.trace);
  const held=F.environment(h.id,8);
  const target=lag(group[8].g);
  equal(held.linked.w.lag,target);
  equal(held.linked.p.X,held.independent.p.X);equal(held.linked.p.y,held.independent.p.y);
  const check=oracle(h.target,group[8].g);
  for(const k of ['first','replies','truth'])check[k].forEach((q,i)=>eq(q,held.linked.w[k][i]));
  const stats={};
  const exec=(t,x)=>typeof t==='number'?x[t]:M.apply(held.ops[t[0]],exec(t[1],x),exec(t[2],x));
  for(const k of ['linked','independent']){
    const {p,w}=held[k],out=h[k].out,X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
    if(Object.keys(out).length!==9)throw Error('arms');
    equal(out.fixed.trace.map(t=>t[0]),out.empty.trace.map(t=>t[0]));
    stats[k]={};
    for(const [name,run] of Object.entries(out)){
      if(run.trace.length!==4||run.trees.length!==5)throw Error('budget');
      const ids=T.ar(8);
      function verify(tree,J,loss){
        const x=J.map(i=>exec(tree,X[i])),y=J.map(i=>Y[i]),b=P.avg(y),a=P.avg(x);
        let n=0,d=.03;for(let t=0;t<J.length;t++){n+=x[t]*(y[t]-b);d+=(x[t]-a)**2}
        eq(loss,P.avg(w.query.map((z,j)=>(b+n/d*(exec(tree,z)-a)-w.truth[j])**2)));
      }
      for(let t=0;t<5;t++){
        verify(run.trees[t],ids,run.loss[t]);
        if(t<4){
          const [r,mu,s,y]=run.trace[t];
          if(!Number.isInteger(r)||r<0||r>23||ids.includes(r+8)||!Number.isFinite(mu+s)||s<0)throw Error('buyer');
          eq(y,w.replies[r]);ids.push(r+8);
        }
      }
      run.trees.forEach((q,j)=>verify(q,T.ar(32),run.refits[j]));
      stats[k][name]=run.trees.map(t=>+(C.lag(t).join()===w.lag.join()));
    }
  }
  // Initial medoid may differ as it is chosen on the visible offer pool.
  // The settled observations and the learned time distribution must agree.

  const initialMatch=[];
  for(const k of ['linked','independent']){
    const p=held[k].p;
    const v=U.compiler(p,held.ops).solve(mem,0)(()=>{throw Error('unpaid')});
    equal(v.trees[0],h[k].out.all.trees[0]);
    initialMatch.push(v.trees[0]);
  }
  const same=JSON.stringify(initialMatch[0])===JSON.stringify(initialMatch[1]);
  return {id:h.id,tests,max,same,stats,right,newPaths,shape:shape(group[8].g)};
}
if(require.main===module)for(const f of process.argv.slice(2)){
  for(const a of fs.readFileSync(__dirname+'/'+f,'utf8').trim().split('\n').map(JSON.parse))console.log(JSON.stringify(check(a)));
}
