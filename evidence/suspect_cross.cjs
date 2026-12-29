'use strict';
// Post-hoc acquisition interventions on the largest regressions only.
const T=require('./temporal.cjs'),A=require('./alternatives.cjs'),S=require('./suspect.cjs'),
 P=require('./prior.cjs'),L=require('./reliable.cjs'),m=require('./suspect_prior.json'),
 E=require('./suspect_panel.cjs'),R=require('./suspect_read.cjs');
function cross(h,j){
  const {host,p,twins}=E.scene(h.i),q=L.parts(host),engine=S.engine(q.repair,p),w=twins[j];
  const ids=k=>h.out[k][j].trace.map(t=>t[0]),full=ids('full'),generic=ids('generic');
  const X=p.X.concat(p.offers),Y=p.y.concat(w.replies);
  const cases={full,generic};
  for(let k=0;k<4;k++)if(!full.includes(generic[k]))cases['swap'+k]=full.map((v,l)=>k===l?generic[k]:v);
  const modes={full:m.full,generic:S.generic},out={};
  for(const [name,seq] of Object.entries(cases)){
    const rows=T.ar(8).concat(seq.map(i=>i+8));
    const models={};
    for(const [k,prior] of Object.entries(modes)){
      const trial=A.test(engine(prior),p,w,seq);
      const v=trial.tree;
      const t=h.out.generic[j].trees[4],values=z=>X.map(x=>S.value(z,q.repair,x)),f=values(t),g=values(h.out.full[j].trees[4]);
      const fit=S.solver(rows.map(i=>Y[i]),prior);
      const other={...fit(rows.map(i=>g[i]))},candidate={...fit(rows.map(i=>f[i]))};
      const gap=other.log-candidate.log;
      const prediction=i=>Math.abs(other.a*g[i]+other.b-candidate.a*f[i]-candidate.b);
      if(name===k&&Math.abs(trial.loss[0]-h.out[k][j].fits[4])>1e-10)throw Error('replay');
      models[k]={tree:v,loss:trial.loss,gap,maxPaid:Math.max(...seq.map(i=>prediction(i+8))),
        maxUnpaid:Math.max(...T.ar(24).filter(i=>!seq.includes(i)).map(i=>prediction(i+8))),
        fullSuspicion:other.prob,genericSuspicion:candidate.prob};
    }
    out[name]={seq,models};
  }
  return {i:h.i,j,out};
}
if(require.main===module)for(const row of R.read().slice(0,128))
 for(const j of [0,1])if(row.out.full[j].fits[4]-row.out.generic[j].fits[4]>.05)
   console.log(JSON.stringify(cross(row,j)));
