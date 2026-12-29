'use strict';
// Exploratory causal accounting after the locked run. Reconstruct only the
// selected policy, never ask the learner to choose using downstream scores.
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),P=require('./prior.cjs'),
 S=require('./span_panel.cjs'),K=require('./span_host.cjs'),V=require('./hinge_panel.cjs'),
 G=require('./retain.cjs'),T=require('./temporal.cjs'),J=require('./judge_panel.cjs'),
 assert=require('node:assert/strict');
function replay(h,r,key){
 const s=S.source(h,key),host=key==='smooth'?K:B,a=r.data[key].active,name=a.choices.agent;
 const p={...s.p,offers:a.proposal.asks.map(z=>z.x).concat(s.p.offers.slice(0,22))};
 const eng=V.build({...s,p},name),out={};
 for(const kind of ['familiar','changed']){
    const w=host.experiment(h.id,kind,S.seed).worlds[r.site],keep=a.record[kind][name];
    const first=p.y.concat(w.replies.slice(0,6));
    const state=eng.e.infer(T.ar(8).concat(T.ar(6,i=>i+10)),first,eng.w);
    const omit={list:G.roster(state.posterior,state.best),best:state.best};
    const score=(stage,m,include)=>{
       const v=J.predict(eng,include?p:s.p,stage,(include?a.y:[]).concat(w.replies.slice(0,m)),w.query);
       return P.avg(v.map((z,i)=>(z-w.truth[i])**2));
    };
    const cells={};
    for(const [t,m] of [6,22].entries()){
       const live=score(keep,m,true);
       assert.equal(live,keep.loss[t]);
       cells[m+10]={live,maskFit:score(keep,m,false),maskSearch:score(omit,m,true),
           maskBoth:score(omit,m,false),replace:r.data[key].plain.record[kind][name].loss[t]};
    }
    out[kind]=cells;
 }
 return out;
}
for(const f of process.argv.slice(2)){
 const base=A.read(f.replace('judge_','querybase_'));
 for(const [j,r] of A.read(f).entries())console.log(JSON.stringify({id:r.id,corner:replay(base[j],r,'corner'),smooth:replay(base[j],r,'smooth')}));
}
