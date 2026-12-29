'use strict';
// Replay only the published actions. No strategy imports. Make followup
// settings unavailable during graph selection, then fit a fresh copy.
const H=require('./design_host.cjs'),D=require('./orientation.cjs'),
 J=require('./polarity_host.cjs'),G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),
 A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function audit(block){
 const start=Date.now(),study=block<24?'design':'repeat',i=block%24;
 require('./hinge.cjs').install();
 const src=A.read(study+'_src_'+i+'.jsonl'),all=A.read(study+'_raw_'+i+'.jsonl');
 const stats={block,n:0,zero:0,wireChanges:0,impactChanges:0,maxErr:0};
 const compare=(x,y)=>{stats.maxErr=Math.max(stats.maxErr,Math.abs(x-y));assert.ok(stats.maxErr<1e-9)};
 for(const [j,h] of src.entries()){
   const q=all[j];assert.equal(q.id,h.id);
   const {p,cases}=H.family(h.id,J.stream(h.id));
   for(const [kind,w] of [['related',cases[0]],['foreign',cases[1]]]){
     const r=q[kind],wire=r.wire;
     if(!wire.intensity)stats.zero++;
     const different=(a,b)=>JSON.stringify(a.trace[1].x)!==JSON.stringify(b.trace[1].x);
     if(r.wireGuess&&different(wire,r.wireGuess))stats.wireChanges++;
     if(different(r.impact,r.upfront))stats.impactChanges++;
     for(const [name,item] of Object.entries(r)){
       assert.equal(item.trace.length,2);
       const offers=item.trace.map(v=>v.x),X=p.X.concat(offers),Y=p.y.concat(offers.map(w.instrument()));
       compare(Y[8],item.trueFirst??item.trace[0].response);
       compare(Y[9],item.trace[1].response);
       if(name==='wireGuess')compare(item.trace[0].response,wire.trace[0].mu);
       if(name==='wireTwin')compare(item.trace[0].response,cases[2].instrument()(offers[0]));
       const m=G.compile({...h.base,p:{X:p.X,offers}},h.rule);
       const graph=D.select(m,ar(10),Y,X).artifact;
       const mse=(x,y)=>P.avg(D.cold(JSON.parse(JSON.stringify(graph)),x,y,w.query).soft.map((v,k)=>(v-w.truth[k])**2));
       compare(item.one,mse(X,Y));compare(item.refit,mse(X.concat(w.follow),Y.concat(w.followY)));
       stats.n++;
     }
   }
 }
 return {...stats,ms:Date.now()-start};
}
if(require.main===module)for(const s of process.argv.slice(2))console.log(JSON.stringify(audit(+s)));
module.exports={audit};
