'use strict';
const M=require('./moment.cjs'),F=require('./transit_panel.cjs'),C=require('./clean_read.cjs'),
  fs=require('node:fs'),P=require('./prior.cjs'),T=require('./temporal.cjs'),B=require('./paths.cjs'),
  R=require('./reliable.cjs'),A=require('./alternatives.cjs');
const J=require('./probe.cjs'),Z=require('./probe_panel.cjs'),Q=require('./pursue.cjs'),
  E=require('./clean_exam.cjs'),U=require('./transit.cjs'),W=require('./tied.cjs'),R0=require('./revision.cjs');
const V=require('./propagate.cjs');
function oracle(i,g,coef){
 const law=W.world(i).law,r=P.rng(477619+71*i),a=.48*r()-.65,b=.48*r()+.17,sign=r()<.5?-1:1;
 function run(t,x){
   if(Number.isInteger(t))return x[t];
   const l=run(t[1],x),m=run(t[2],x),q=law[t[0]];
   let c=q.split?q.left:coef;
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
  equal(h.past.map(v=>v.i).concat(group[8].i),group.map(q=>q.i));
  if(new Set(group.map(q=>JSON.stringify(q.g))).size!==9)throw Error('repeated tree');
  let tests=0,max=0;
  const eq=(a,b)=>{if(!(Math.abs(a-b)<1e-8))throw Error('value '+h.id+' '+a+' '+b);tests++;max=Math.max(max,Math.abs(a-b))};
  const lag=F.clock(h.id);
  const shape=t=>typeof t==='number'?'*':'('+shape(t[1])+shape(t[2])+')';
  if(group.slice(0,8).some(v=>shape(v.g)===shape(group[8].g)))throw Error('same shape');
  const paths=group.slice(0,8).flatMap(v=>U.paths(v.g).map(p=>p.join('')));
  const newPaths=U.paths(group[8].g).filter(x=>!paths.includes(x.join(''))).length;
  const mem=Q.remember(h.past.map(q=>q.tree));

  const m=J.infer(h.past.map(v=>W.world(v.i).practice[0])),{i,g}=group[8];
  equal(m.signed,h.sign);
  const right=group.slice(0,8).filter((v,j)=>C.lag(h.past[j].tree).join()===lag(v.g).join()).length;
  const q=Z.switchPart(i),target=lag(g),stats={};
  const quad=[-1,1].flatMap(t=>[-1,1].map(b=>[t*Math.sqrt((3+2*b*Math.sqrt(6/5))/7),(18-b*Math.sqrt(30))/72]));
  for(const k of ['linked','shifted']){
    const env=Z.world(h.id,k==='shifted'),{p,w,coef}=env;
    const expect=W.world(i).law[0].left.slice();
    if(k==='shifted'){expect[1]*=.41;expect[2]*=1.69}
    equal(expect,coef);
    const check=oracle(i,g,coef);
    equal(w.lag,target);
    for(const name of ['first','replies','truth'])check[name].forEach((x,j)=>eq(x,w[name][j]));
    const out=h[k].arms,X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
    stats[k]={};

    if(Object.keys(out).length!==8)throw Error('arms');
    const short=J.run(m,'adapt',env.meter(),[],5);
    equal(short.trace.map(t=>[t.id,t.mean,t.y,t.free]),h[k].probes);
    const draw=V.proposals(m,short.trace),turn=V.proposals(m,short.trace,true);
    const ref=short.models[4].left;
    const dist=a=>a.left.reduce((s,x,j)=>s+(x-ref[j])**2,0);
    draw.forEach((v,j)=>eq(dist(v),dist(turn[j])));
    const sorted=a=>a.slice().sort((a,b)=>a-b);
    const z=Float64Array.from(T.ar(960,i=>Math.sin(i*71+h.id)));
    const leader=V.top(z,192);
    equal(sorted(leader.map(i=>z[i])),Array.from(z).sort((a,b)=>a-b).slice(-192));
    for(const [name,run] of Object.entries(out)){
      let smooth;
      if(name==='full')smooth=R0.surface(env.reference()).p;
      else if(name==='scale'||name==='eight')smooth=J.run(m,name==='scale'?'scale':'adapt',env.meter()).models[7];
      else smooth=short.models[4];
      const ops=[smooth,q];
      if(['point','eight','scale','full'].includes(name)){
        const b=U.compiler(p,ops).solve(mem.mix,4)(j=>w.replies[j]);
        equal(run.trees,b.trees);equal(run.trace,b.trace);
      }
      if(name==='fixed')equal(run.trace.map(t=>[t[0],t[3]]),out.point.trace.map(t=>[t[0],t[3]]));
      if(name==='joint'){
        const b=V.compiler(p,ops).solve(mem.mix,draw)(j=>w.replies[j]);
        equal(run.trees,b.trees);equal(run.trace,b.trace);
      }
      const exec=(t,x)=>typeof t==='number'?x[t]:M.apply(ops[t[0]],exec(t[1],x),exec(t[2],x));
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
  return {id:h.id,tests,max,stats,right,newPaths,shape:shape(group[8].g)};
}
if(require.main===module)for(const f of process.argv.slice(2)){
  for(const a of fs.readFileSync(__dirname+'/'+f,'utf8').trim().split('\n').map(JSON.parse))console.log(JSON.stringify(check(a)));
}
