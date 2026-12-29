'use strict';
const R=require('./rivals.cjs'),S=require('./suspect.cjs'),T=require('./temporal.cjs'),
  A=require('./alternatives.cjs'),E=require('./suspect_panel.cjs'),L=require('./reliable.cjs'),
  P=require('./prior.cjs'),D=require('./moment_trial.cjs'),prior=require('./suspect_prior.json').full,
  policies=require('./rival_policy.json');
function panel(i){
  const start=Date.now(),{p,twins,host}=E.scene(i),ops=L.parts(host).repair;
  const X=p.X.concat(p.offers),read=S.engine(ops,p)(prior);
  const out=twins.map(w=>{
    // Shared live path. The selection functions receive no host or answers.
    const paid=[],free=T.ar(24),ids=T.ar(8),y=p.y.slice(),trace=[];
    let state=read(ids,y),first=A.choose(state.programs,p.X,p.y,p.offers);
    for(let k=0;k<3;k++){
      const c=T.pick(T.rank(state,free),'info'),answer=w.replies[c.id];
      trace.push([c.id,c.mu,c.variance,answer]);paid.push(c.id);free.splice(free.indexOf(c.id),1);
      y.push(answer);ids.push(c.id+8);state=read(ids,y);
    }
    const current=A.choose(state.programs,ids.map(i=>X[i]),y,p.offers);
    const live=R.workspace(ops,p,current.tree,paid,y,free),blind=R.workspace(ops,p,first.tree,[],p.y,free);
    const scores=T.rank(state,free);
    const pick={base:T.pick(scores,'info').id,variance:T.pick(scores,'variance').id};
    for(const [name,wgt] of Object.entries(policies)){
      if(name!=='stop')pick[name]=free[R.choose((name==='blind'?blind:live).features,wgt)];
    }
    const feature=live.features[free.indexOf(pick.learn)].concat(1);
    const expected=feature.reduce((s,v,j)=>s+v*policies.stop[j],0);
    pick.stop=expected>0?pick.learn:-1;
    pick.halt=-1;
    const frozen={};
    for(const id of new Set(Object.values(pick))){
      const c=scores.find(v=>v.id===id);
      const a=id<0?ids:ids.concat(8+id),b=id<0?y:y.concat(w.replies[id]);
      const x=a.map(i=>X[i]),q=id<0?current:A.choose(read(a,b).programs,x,b,p.offers);
      frozen[id]={q,x,b,decision:c?[id,c.mu,c.variance,b.at(-1)]:null};
    }
    const result={};
    for(const [id,{q,x,b,decision}] of Object.entries(frozen)){
      const loss=(x,y)=>P.avg(D.deploy(q,x,y,w.query).map((z,k)=>(z-w.truth[k])**2));
      result[id]={tree:q.tree,decision,loss:[loss(x,b),loss(X,p.y.concat(w.replies))]};
    }
    return {trace,initial:first.tree,pick,expected,result};
  });
  return {i,out,ms:Date.now()-start};
}
module.exports={panel};
if(require.main===module)for(let i of process.argv.slice(2))console.log(JSON.stringify(panel(+i)));
