'use strict';
const L=require('./reliable.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),
 H=require('./curve_host.cjs'),D=require('./moment_trial.cjs'),A=require('./alternatives.cjs'),
 W=require('./tied.cjs');
// Held out family: the switching curve changes slope at two unseen knots.
// Generate component and recipient observations from the same new law.
function direct(i,truth,H=3){
  const ar=T.ar,u=P.rng(9600+39*i),f=()=>2*u()-1;
  const noise=()=>.03*Math.sqrt(-2*Math.log(1-u()))*Math.cos(2*Math.PI*u());
  const D=P.language([],4).graph;
  const g=D[Math.floor(u()*D.length)];
  const assign=ar(4,()=>Math.floor(u()*H));
  const perm=ar(4);
  for(let j=3;j>0;j--){const k=Math.floor(u()*(j+1));[perm[k],perm[j]]=[perm[j],perm[k]]}
  // The twin varies the lag of each read, preserving the settled response.
  const other=assign.map(v=>(v+1+Math.floor(u()*(H-1)))%H);
  const gain=(u()<.5?1:-1)*(.7+.7*u()),bias=f()/2;
  const X=ar(8,()=>{const v=ar(4,f);return ar(H,()=>v).flat()});
  const offers=ar(24,()=>{
    const v=ar(4,f),k=Math.floor(u()*4)+1,order=perm.slice();
    for(let j=3;j>0;j--){const k=Math.floor(u()*(j+1));[order[k],order[j]]=[order[j],order[k]]}
    return ar(4*H,j=>j>=4&&order.indexOf(j%4)<k?f():v[j%4]);
  });
  const query=ar(96,()=>ar(4*H,f)),all=X.concat(offers,query),err=all.map(noise);
  const twins=[assign,other].map(lag=>{
    const y=all.map((x,j)=>bias+gain*truth(g,lag.map((l,k)=>x[4*l+k]))+err[j]);
    return {first:y.slice(0,8),replies:y.slice(8,32),query,truth:y.slice(32),lag};
  });
  if(JSON.stringify(twins[0].first)!==JSON.stringify(twins[1].first))throw Error('different prefix');
  return {public:{X,offers,y:twins[0].first},twins};
}
function corner(i){
  const {practice,law}=W.world(i),r=P.rng(477619+71*i);
  const a=-.65+.48*r(),b=.17+.48*r(),dir=r()<.5?-1:1;
  const shift=z=>dir*(.36*Math.abs(z-a)-.45*Math.abs(z-b)-.02);
  function truth(t,x){
    if(typeof t==='number')return x[t];
    const l=truth(t[1],x),m=truth(t[2],x),q=law[t[0]];
    if(!q.split)return D.evalNode(q,l,m);
    const [u,v,h]=q.split;
    return D.evalNode({...q,split:[u,v,h+shift(v*l-u*m)]},l,m);
  }
  function channel(j){
    const t=[j,0,1],noise=practice[j].map(([x,y,z])=>z-P.run(t,law,[x,y]));
    const query=x=>truth(t,x);
    return {rows:practice[j].map(([x,y],k)=>[x,y,query([x,y])+noise[k]]),budget(){
      let n=96;
      return x=>{if(n>=128||x.some(v=>Math.abs(v)>1))throw Error('budget');return query(x)+noise[n++]};
    }};
  }
  return {channel,scenario:()=>direct(i,truth)};
}
function panel(i,w){
  const start=Date.now(),shape=i%2?'corner':'arc',host=i%2?corner(i):H.teacher(i,shape);
  const {public:p,twins}=host.scenario(),q=L.parts(host);
  const repair=L.build(q.repair,p),trim=L.build(q.trim,p);
  const wide=w=>repair.read(w,false,.45);
  const methods={ridge:repair.read([],"reduced"),ordinary:repair.read([]),wide:wide([]),learn:wide(w.learn.w),prior:wide(w.prior.w),
    early:wide(w.early.w),reverse:wide(w.reverse.w),trim:trim.read([])};
  const out={},X=p.X.concat(p.offers);
  for(const [name,read] of Object.entries(methods)){
    out[name]=twins.map((recipient,b)=>{
      const trial=(forced=null)=>{
        const v=T.play(p,read,j=>recipient.replies[j],'info',forced);
        const x=v.ids.map(j=>X[j]);
        const art=A.choose(v.art,x,v.y,p.offers),initial=A.choose(v.initial,p.X,p.y,p.offers);
        const score=(q,x,y)=>P.avg(D.deploy(q,x,y,recipient.query).map((z,j)=>(z-recipient.truth[j])**2));
        return {tree:art.tree,initial:initial.tree,trace:v.trace,loss:[score(art,x,v.y),score(art,X,p.y.concat(recipient.replies))],
          start:score(initial,p.X,p.y),frozen:score(initial,x,v.y)};
      };
      const own=trial();
      if(name==='learn'){
        const fixed=trial(out.ordinary[b].trace.map(t=>t[0]));
        const all=p.y.concat(recipient.replies);
        function restart(ids){
          const x=ids.map(i=>X[i]),y=ids.map(i=>all[i]);
          const art=A.choose(read(ids,y).programs,x,y,p.offers);
          const score=(x,y)=>P.avg(D.deploy(art,x,y,recipient.query).map((z,j)=>(z-recipient.truth[j])**2));
          return {tree:art.tree,now:score(x,y),common:score(X,all)};
        }
        // Replay has a matched number of slots but no new information.
        const replay=restart(T.ar(12,j=>j%8)),full=restart(T.ar(32));
        return {...own,fixed,replay,full};
      }
      return own;
    });
  }
  // Use the exact old buyer as a baseline, including its original discretization.
  const original=A.compile(q.repair[0],[q.repair[1]],p,true);
  out.original=twins.map(w=>A.test(original,p,w));
  return {i,shape,lag:twins.map(w=>w.lag),out,ms:Date.now()-start};
}
module.exports={corner,panel,direct};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i,require('./reliability_weights.json'))));
