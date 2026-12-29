'use strict';
// Read the most consequential source failure after scoring. Both paths
// receive the same charged budget. No hidden true model for the search.
const A=require('./internal_panel.cjs'),H=require('./polarity_host.cjs'),B=require('./polarity_device.cjs'),
 S=require('./switch_source.cjs'),G=require('./polarity_graph.cjs'),U=require('./polarity_trust.cjs'),
 E=require('./motif_engine.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
const h=A.read('contextbase_0.jsonl')[2],r=A.read('polarity_0.jsonl')[2];
const {p,cases,key}=B.family(h.id,H.stream(h.id)),s=S.source(h,key,p),d=cases[0],X=p.X.concat(p.offers),Y=p.y.concat(d.replies);
const old=G.compile({...s,models:{full:s.models.original}},r.rule),revised=G.compile(s,r.rule);
const out={id:h.id};
for(const [label,m] of [['revised',revised],['joint',revised.concat(old)]]){
 const q=G.investigate(m,p,j=>d.replies[j]),u=U.decide(m,q.trace,p);
 const fit=g=>{
    const f=E.levels.map(t=>({t,...E.affine(q.at.map(j=>G.run(g,X[j],t)),q.y)})).sort((a,b)=>a.err-b.err)[0];
    return {t:f.t,mse:P.avg(q.at.map(j=>(Y[j]-f.a*G.run(g,X[j],f.t)-f.b)**2)),forecast:x=>f.a*G.run(g,x,f.t)+f.b};
 };
 const v=fit({...u.chosen,ops:[s.smooth,s.models.original]}),w=fit({...u.chosen,ops:[s.smooth,s.models.full]});
 const delta=x=>Math.abs(v.forecast(x)-w.forecast(x)),ids=q.trace.map(a=>a[0]);
 out[label]={ids,selectedOld:u.chosen.ops[1]===s.models.original,old:v,revised:w,
    maxPurchased:Math.max(...ids.map(i=>delta(p.offers[i]))),heldDifferences:d.query.filter(x=>delta(x)>.1).length,
    maxHeld:Math.max(...d.query.map(delta)),offersWithGap:ar(24).filter(j=>delta(p.offers[j])>.1)};
}
console.log(JSON.stringify(out,null,1));
