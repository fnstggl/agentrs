'use strict';
// A development intervention. Reconsider the source revision. On the
// original active IDs compare two source programs separately, a joint
// search, and allowing the latter to change the experiments themselves.
const H=require('./polarity_host.cjs'),D=require('./polarity_device.cjs'),A=require('./internal_panel.cjs'),
 G=require('./polarity_graph.cjs'),U=require('./polarity_trust.cjs'),S=require('./switch_source.cjs'),
 E=require('./motif_engine.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function test(h,r){
 const start=Date.now(),ctx=H.stream(h.id),{key,p,cases}=D.family(h.id,ctx),s=S.source(h,key,p);
 const old=G.compile({...s,models:{full:s.models.original}},r.rule),revised=G.compile(s,r.rule);
 const both=revised.concat(old);
 const out={id:h.id};
 function run(d,suffix){
   const X=p.X.concat(p.offers),y=p.y.concat(d.replies);
   function solve(label,m,ids=null){
     const q=G.investigate(m,p,j=>d.replies[j],ids);
     const t=U.decide(m,q.trace,p);
     function score(g,i){
        const z=U.fit(g,i.map(j=>X[j]),i.map(j=>y[j]),d.query);
        return P.avg(z.map((v,j)=>(d.truth[j]-v)**2));
     }
     out[label+suffix]=[score(t.chosen,q.at),score(t.chosen,ar(32)),+(t.chosen.ops[1]===s.models.original),t.odds];
     return q.at.slice(8).map(i=>i-8);
   }
   const j=solve('revised',revised);
   solve('old',old,j);solve('pool',both,j);solve('reask',both);solve('fixed',both,ar(8));
   const expected=r.arms[suffix?'awaySelect':'ownSelect'];
   assert.ok(out['revised'+suffix].slice(0,2).every((v,i)=>Math.abs(v-expected[16*(i+1)])<1e-9));
 }
 run(cases[0],'');run(cases[1],'Away');out.ms=Date.now()-start;return out;
}
for(const j of process.argv.slice(2)){
 const r=A.read('polarity_'+j+'.jsonl');
 for(const [i,h] of A.read('contextbase_'+j+'.jsonl').entries())console.log(JSON.stringify(test(h,r[i])));
}
