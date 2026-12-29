'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),P=require('./prior.cjs'),
 S=require('./span_panel.cjs'),K=require('./span_host.cjs'),E=require('./motif_engine.cjs'),
 V=require('./hinge_panel.cjs'),G=require('./retain.cjs'),C=require('./exceptions.cjs'),
 T=require('./temporal.cjs'),J=require('./judge_panel.cjs'),H=require('./judge_host.cjs');
function evaluate(eng,p,w,y){
 const state=eng.e.infer(T.ar(16),p.y.concat(y.slice(0,8)),eng.w);
 const list=G.roster(state.posterior,state.best);
 const model=eng.pack(list);
 function fit(n,roster,repeat=false){
   const X=p.X.concat(p.offers.slice(0,n)),Y=p.y.concat(y.slice(0,n));
   if(repeat){X.push(...X);Y.push(...Y)}
   const Q=w.query;
   const plain=G.predictions(roster,G.fit(roster,X,Y),Q,state.best).joint;
   const v=C.refit(roster,X,Y,Q);
   const preds=G.predictions(roster,G.fit(roster,X,Y),X,state.best).joint;
   const error=Y.map((z,i)=>Math.abs(z-preds[i]));
   const drop=error.indexOf(Math.max(...error));
   const cut=x=>x.filter((_,i)=>i!==drop);
   const trim=G.predictions(roster,G.fit(roster,cut(X),cut(Y)),Q,state.best).joint;
   return {plain:Array.from(plain),trim:Array.from(trim),robust:v.z,diagnostic:{work:v.work,any:v.any,first:v.p[8]+v.p[9],drop}};
 }
 const early=fit(8,model),late=fit(24,model);
 return {list,best:state.best,early,late,repeat:fit(8,model,true)};
}
function trial(h){
 const start=Date.now(),data={},site=P.rng(91341+h.id*511)()<.5?'middle':'deep';
 for(const key of ['corner','smooth']){
   const s=S.source(h,key),host=key==='smooth'?K:B;
   const d=J.design(s,P.rng(80701+h.id*17),H.meter(h.id,key),'active');
   const programs={original:V.build(s,'original'),full:V.build(s,'full'),active:V.build({...s,p:d.p},d.choices.agent)};
   const target=data[key]={commit:d.choices.agent,record:{}};
   for(const kind of J.kinds){
     const w=host.experiment(h.id,kind,S.seed).worlds[kind==='stable'?kind:site];
     const err=z=>P.avg(z.map((v,i)=>(v-w.truth[i])**2));
     const a=evaluate(programs.original,s.p,w,w.replies),b=evaluate(programs.full,s.p,w,w.replies),
           c=evaluate(programs.active,d.p,w,d.y.concat(w.replies.slice(0,22)));
     const loss={},diag={};
     for(const t of ['early','late','repeat']){
        const o=loss[t]={original:err(a[t].plain),full:err(b[t].plain)};
        for(const m of ['plain','robust','trim']){
           o[m]=err(a[t][m].map((v,j)=>(v+b[t][m][j])/2));
           o['active_'+m]=err(c[t][m]);
        }
        diag[t]=[a,b,c].map(v=>v[t].diagnostic);
     }
     target.record[kind]={loss,diag,roster:[a,b,c].map(({best,list})=>[best,list])};
   }
 }
 return {id:h.id,site,data,ms:Date.now()-start};
}
module.exports={evaluate,trial};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
