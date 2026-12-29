'use strict';
// Verify all executed trees and refits, with explicit removal of each
// suspect observation, direct residuals and summed unnormalized densities.
const M=require('./moment.cjs'),L=require('./reliable.cjs'),P=require('./prior.cjs'),
      H=require('./curve_host.cjs'),E=require('./clean_exam.cjs'),R=require('./clean_read.cjs'),
      m=require('./suspect_prior.json').full,fs=require('node:fs');
const sum=x=>x.reduce((a,b)=>a+b,0),sq=x=>x*x;
function fit(x,y,robust){
  if(!robust){
    const a=P.avg(x),b=P.avg(y);
    const slope=sum(x.map((v,i)=>(v-a)*(y[i]-b)))/(.03+sum(x.map(v=>sq(v-a))));
    return {slope,intercept:b-a*slope};
  }
  const lambda=sq(m.sigma/m.spread),mu=sq(m.sigma/m.offset);
  function gamma(a){return a===.5?Math.sqrt(Math.PI):a===1?1:(a-1)*gamma(a-1)}
  const models=[];
  for(let drop=-1;drop<x.length;drop++){
    const X=x.filter((_,i)=>i!==drop),Y=y.filter((_,i)=>i!==drop);
    const weight=drop<0?1:m.rate/(1-m.rate)*Math.exp(-.5*y[drop]**2)/Math.sqrt(2*Math.PI);
    const n=X.length,c=n+mu,l=sum(X)/c,t=sum(Y)/c,v=lambda+sum(X.map(sq))-c*sq(l);
    for(const center of [m.center,-m.center]){
      const slope=(sum(X.map((u,i)=>u*(Y[i]-t)))+lambda*center)/v,intercept=t-slope*l;
      const rss=sum(X.map((u,i)=>sq(Y[i]-u*slope-intercept)))+lambda*sq(slope-center)+mu*sq(intercept);
      const density=weight*gamma(1.5+n/2)*Math.pow(Math.PI,-n/2)/Math.sqrt(v*c)*
        Math.pow(rss+3*sq(m.sigma),-(1.5+n/2));
      models.push({slope,intercept,density,drop});
    }
  }
  const combine=f=>sum(models.map(v=>f(v)*v.density))/sum(models.map(v=>v.density));
  return {slope:combine(v=>v.slope),intercept:combine(v=>v.intercept),prob:combine(v=>+(v.drop>=0)),
    mode:models.reduce((a,b)=>b.density>a.density?b:a).drop};
}
function check(h){
  if(h.i%2)require('./law_check.cjs').test(h.i);
  const host=h.i%2?E.corner(h.i):H.teacher(h.i,'arc'),{public:p,twins}=host.scenario(),ops=L.parts(host);
  const rows=p.X.concat(p.offers),answers=p.y.slice();
  let stale=-1;
  if(h.stress){
    const u=P.rng(5251707+31*h.i);stale=Math.floor(8*u());
    answers[stale]=answers[(stale+1+Math.floor(7*u()))%8];
  }
  let tests=0,max=0,hit=0;
  const eq=(a,b)=>{if(!(Math.abs(a-b)<1e-8))throw Error(h.i+' '+a+' vs '+b);max=Math.max(max,Math.abs(a-b));tests++};
  if(Object.keys(h.out).length!==7)throw Error('arms');
  for(const [name,pair] of Object.entries(h.out)){
    if(pair.length!==2||JSON.stringify(pair[0].trees[0])!==JSON.stringify(pair[1].trees[0])||
      pair[0].trace[0][0]!==pair[1].trace[0][0])throw Error('identical prefix');
    const op=name==='trim'?ops.trim:ops.repair;
    const exec=(t,x)=>typeof t==='number'?x[t]:M.apply(op[t[0]],exec(t[1],x),exec(t[2],x));
    for(const [j,v] of pair.entries()){
      const w=twins[j],Y=answers.concat(w.replies);
      if(h.lag[j].join()!==w.lag.join())throw Error('delay');
      if(name==='full'){
        if(v.fixed.trace.some((t,k)=>t[0]!==h.out.ordinary[j].trace[k][0]))throw Error('choice');
        if(stale>=0&&v.robust[0].mode===stale)hit++;
      }
      for(const a of [v,v.fixed].filter(Boolean)){
        const ids=Array.from({length:8},(_,i)=>i);
        if(a.trace.length!==4||a.trees.length!==5||a.fits.length!==5)throw Error('steps');
        function assess(t,index,loss,cold){
          R.lag(t);
          const f=fit(index.map(k=>exec(t,rows[k])),index.map(k=>Y[k]),cold);
          if(cold){eq(f.prob,cold.prob);eq(f.mode,cold.mode)}
          eq(loss,P.avg(w.query.map((x,i)=>sq(f.slope*exec(t,x)+f.intercept-w.truth[i]))));
        }
        for(let k=0;k<5;k++){
          assess(a.trees[k],ids,a.fits[k]);
          if(k<4){
            const [i,mu,z,r]=a.trace[k];if(!Number.isInteger(i)||i<0||i>=24||ids.includes(8+i)||!Number.isFinite(mu+z)||z<0)throw Error('trace');
            ids.push(8+i);eq(r,w.replies[i]);
          }
        }
        const all=rows.map((_,i)=>i);
        assess(a.trees[4],all,a.common);
        [ids,all].forEach((x,k)=>assess(a.trees[4],x,a.robust[k].loss,a.robust[k]));
      }
    }
  }
  return {i:h.i,tests,max,stale,hit};
}
module.exports={fit,check};
if(require.main===module)for(const f of process.argv.slice(2)){
  const rows=fs.readFileSync(__dirname+'/'+f,'utf8').trim().split('\n').map(JSON.parse);
  for(const h of rows)console.log(JSON.stringify(check(h)));
}
