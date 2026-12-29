'use strict';
// Generate executable alternatives to the current decision. Learn how to
// choose an experiment from the results of earlier completed investigations.
const S=require('./suspect.cjs'),T=require('./temporal.cjs'),L=require('./reliable.cjs'),
 P=require('./prior.cjs'),E=require('./suspect_panel.cjs'),m=require('./suspect_prior.json').full;
const {ar}=T,avg=P.avg,sq=x=>x*x;
function neighborhood(t){
  let out=[t];
  function replace(q,x,y){
    return q===x?y:typeof q==='number'?q:[q[0],replace(q[1],x,y),replace(q[2],x,y)];
  }
  function walk(q){
    if(typeof q==='number'){
      for(let i=q%4;i<12;i+=4)if(i!==q)out.push(replace(t,q,i));
      return;
    }
    out.push(replace(t,q,[1-q[0],q[1],q[2]]));walk(q[1]);walk(q[2]);
  }
  walk(t);
  for(let i=0;i<4;i++)for(let j=0;j<i;j++){
    function swap(q){return typeof q==='number'?(q%4===i?3*4+q:q):[q[0],swap(q[1]),swap(q[2])]}
    const leaves=[];
    function collect(x){if(typeof x==='number')leaves[x%4]=x;else{collect(x[1]);collect(x[2])}}
    collect(t);
    out.push(replace(replace(swap(t),leaves[j],leaves[i]),leaves[i]+12,leaves[j]));
  }
  if(new Set(out.map(JSON.stringify)).size!==18)throw Error('neighbors');
  return out;
}
function workspace(ops,p,tree,paid,y,free){
  const ids=ar(8).concat(paid.map(i=>8+i)),X=p.X.concat(p.offers),fit=S.solver(y,m);
  if(ids.length!==y.length)throw Error('paid');
  const models=neighborhood(tree).map(t=>{
    const v=X.map(x=>S.value(t,ops,x)),z=ids.map(i=>v[i]),q={...fit(z)};
    return {t,z,q,u:free.map(i=>v[i+8]),pred:free.map(i=>q.a*v[i+8]+q.b)};
  });
  const [now,...rivals]=models;
  const norm=a=>{const b=Math.max(...a),w=a.map(x=>Math.exp(x-b)),z=w.reduce((s,v)=>s+v,0);return w.map(x=>x/z)};
  const delta=rivals.map(r=>r.q.log-now.q.log);
  const rel=norm(delta.map(x=>.5*x)),gaps=rivals.map(r=>r.pred.map((z,i)=>sq(z-now.pred[i])));
  const cost=gaps.map(v=>avg(v.map(x=>Math.min(x,1))));
  const risk=norm(delta.map((x,j)=>.5*x+Math.log(cost[j]+1e-6)));
  const best=risk.indexOf(Math.max(...risk));
  const features=free.map((id,k)=>{
    const d=gaps.map(a=>a[k]),sat=a=>d.map(x=>x/(x+a)),mean=(v,w)=>avg(v.map((a,i)=>a*w[i]))*w.length;
    const stable=sat(.01),large=sat(.09);
    const a=mean(stable,rel),b=mean(stable,risk);
    const pressure=Math.min(1,Math.exp(Math.max(...delta)));
    const v=p.offers[id],movement=avg(ar(4,i=>Math.min(1,Math.abs(v[i]-v[i+4])+Math.abs(v[i]-v[i+8]))));
    return [b,a,mean(large,risk),mean(sat(.002),risk),avg(stable),stable[best],
      b*pressure,b*now.q.prob,b*Math.min(1,Math.abs(now.pred[k])),
      Math.min(1,Math.abs(now.pred[k])),movement,Math.log1p(mean(d,risk)*10)*.5,
      ...[[0,8],[8,11],[11,17]].map(([i,j])=>avg(stable.slice(i,j)))];
  });
  return {models,features};
}
function example(h,j,ops,p,w){
  const v=h.out.full[j],paid=v.trace.slice(0,3).map(t=>t[0]),free=ar(24).filter(i=>!paid.includes(i));
  const y=p.y.concat(paid.map(i=>w.replies[i]));
  const {models,features}=workspace(ops,p,v.trees[3],paid,y,free);
  const masked=workspace(ops,p,v.trees[0],[],p.y,free).features;
  // Reopen each affordable action on the archived 32 rows and score the
  // selected local computation on the other 20, with initial error subtracted.
  const gain=free.map((id,k)=>{
    const fit=S.solver(y.concat(w.replies[id]),m);
    let q=null,r=null;
    for(const a of models){
      const b=fit(a.z.concat(a.u[k]));
      if(!q||b.log>q.log){q={...b};r=a}
    }
    const error=f=>avg(free.map((i,l)=>l===k?0:sq(f(l)-w.replies[i])))*free.length/(free.length-1);
    return Math.log(.002+error(l=>models[0].pred[l]))-Math.log(.002+error(l=>r.u[l]*q.a+q.b));
  });
  return {i:h.i,j,features,masked,gain,free};
}
function train(data,key='features',shift=0,stop=false){
  const d=data[0][key][0].length+Number(stop);
  const A=ar(d,i=>ar(d+1,j=>i===j?2:0));
  for(const s of data){
    const X=stop?s[key].map(x=>x.concat(1)):s[key],y=s.gain.map(v=>Math.max(-2,Math.min(2,v))),mu=stop?0:avg(y),u=ar(d,i=>stop?0:avg(X.map(x=>x[i])));
    for(let i=0;i<X.length;i++){
      const z=u.map((v,j)=>X[i][j]-v);
      for(let j=0;j<d;j++)for(let k=0;k<=d;k++)A[j][k]+=z[j]*(k===d?y[(i+shift)%y.length]-mu:z[k]);
    }
  }
  for(let i=0;i<d;i++){
    const v=A[i][i];for(let j=i;j<=d;j++)A[i][j]/=v;
    for(let j=0;j<d;j++)if(i!==j){const a=A[j][i];for(let k=i;k<=d;k++)A[j][k]-=a*A[i][k]}
  }
  return A.map(r=>r[d]);
}
function policies(data){
  return {learn:train(data),blind:train(data,'masked'),cross:train(data,'features',10),
    early:train(data.slice(0,32)),fixed:[1],stop:train(data,'features',0,true)};
}
function choose(F,w){
  const score=F.map(x=>w.reduce((s,v,j)=>s+v*x[j],0));return score.indexOf(Math.max(...score));
}
module.exports={workspace,train,example,policies,choose,neighborhood};
if(require.main===module){
 const data=require('./suspect_read.cjs').read();
 for(const s of process.argv.slice(2)){
   const h=data[+s];if(!h||h.stress)throw Error('practice only');
   const {host,p,twins}=E.scene(h.i),ops=L.parts(host).repair;
   console.log(JSON.stringify(twins.map((w,j)=>example(h,j,ops,p,w))));
 }
}
