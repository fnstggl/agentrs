'use strict';
const H=require('./polarity_host.cjs'),D=require('./polarity_meter.cjs'),A=require('./internal_panel.cjs'),
 G=require('./polarity_graph.cjs'),U=require('./polarity_trust.cjs'),S=require('./switch_source.cjs'),
 L=require('./polarity_design.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function test(h,r){
 const start=Date.now(),ctx=H.stream(h.id),{key,p,cases}=D.family(h.id,ctx),s=S.source(h,key,p),d=cases[0];
 const out={id:h.id};
 const a=L.plan(s,h.id*59+511377);
 const original=G.compile(s,r.rule);
 let count=0;
 // Obtain the 8th action, masking its reply completely.
 const order=G.investigate(original,p,j=>++count===8?0:d.replies[j]).at.slice(8).map(x=>x-8);
 assert.deepEqual(order,r.trace.map(q=>q[0]));
 for(const [name,probe,mode] of [['direct',a.test,'direct'],['either',a.test,'either'],['random',a.blind,'either']]){
   let probes=0;
   const z=L.solve(s,r.rule,probe,j=>d.replies[j],x=>{assert.equal(++probes,1);return d.measure(x)},order,mode);
   assert.equal(z.paid,8);
   const X=p.X.concat(z.p.offers),y=p.y.concat(d.replies);
   y[8+order[7]]=z.observed;
   const loss=ix=>P.avg(U.fit(z.graph,ix.map(i=>X[i]),ix.map(i=>y[i]),d.query).map((v,i)=>(v-d.truth[i])**2));
   out[name]=[loss(z.at),loss(ar(32)),z.oldWins,z.graph.ops[1]===s.models.original];
   if(name==='direct')out.probe={...probe,observed:z.observed};
 }
 out.ms=Date.now()-start;return out;
}
for(const j of process.argv.slice(2)){
 const r=A.read('polarity_'+j+'.jsonl');
 for(const [i,h] of A.read('contextbase_'+j+'.jsonl').entries())console.log(JSON.stringify(test(h,r[i])));
}
