'use strict';
// Same sensors and calibration, new interventions and disjoint switches.
// Only the first experiment may differ. Second uses the impact rule.
const G=require('./polarity_graph.cjs'),V=require('./value.cjs'),P=require('./prior.cjs'),
 A=require('./internal_panel.cjs'),H=require('./polarity_host.cjs'),D=require('./horizon_host.cjs'),
 U=require('./value_trust.cjs'),{ar}=require('./temporal.cjs'),W=require('./horizon_weights.json');
function test(h){
 require('./hinge.cjs').install();
 const start=Date.now(),context=H.stream(h.id),{p,cases}=D.family(h.id,context);
 const old=require('./polarity_meter.cjs').family(h.id,context);
 if(JSON.stringify([old.p.X,old.p.y])!==JSON.stringify([p.X,p.y]))throw Error('calibration changed');
 const used=new Set(old.p.offers.concat(old.cases[0].query).map(x=>x[13]));
 if(p.offers.concat(cases[0].query).some(x=>used.has(x[13])))throw Error('switch collision');
 const m=G.compile({...h.base,p},h.rule),options=V.choices(m,p,ar(8),p.y);
 const out={id:h.id},X=p.X.concat(p.offers);
 for(const [t,w] of [['related',cases[0]],['foreign',cases[1]]]){
    const z=out[t]={},Y=p.y.concat(w.replies);
    for(const [key,policy] of Object.entries({now:W.full.now,later:W.full.later,
      early:W.early.later,selective:W.full.selective,impact:'impact',fixed:'fixed'})){
       const first=V.pick(options,policy),j=first.j;
       const ix=ar(8).concat(8+j),y=p.y.concat(w.replies[j]);
       const second=V.pick(V.choices(m,p,ix,y),'impact'),k=second.j;
       if(k===j)throw Error('duplicate');
       const at=ix.concat(8+k);
       const trace=[first,second].map(q=>[q.j,q.mu,q.variance,...q.predicted,w.replies[q.j]]);
       const u=U.decide(m,trace,p);
       const loss=(g,a)=>P.avg(U.fit(g,a.map(i=>X[i]),a.map(i=>Y[i]),w.query).map((v,i)=>(v-w.truth[i])**2));
       const committed=V.estimate(m,at,at.map(i=>Y[i])).graph;
       z[key]={ids:[j,k],strength:Math.abs(X[j+8][12]),pred:trace.map(a=>a[1]),odds:u.odds,
         first:loss(V.estimate(m,ix,y).graph,ix),now:loss(u.chosen,at),refit:loss(u.chosen,ar(32)),
         forced:loss(committed,at)};
    }
 }
 return {...out,ms:Date.now()-start};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(test(h)));
module.exports={test};
