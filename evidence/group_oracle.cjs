'use strict';
// Post hoc factor replacement only. Truth from the host is permitted
// only in this grading analysis, never in a scored learner or acquisition.
const A=require('./internal_panel.cjs'),H=require('./group_host.cjs'),S=require('./group_stream.cjs'),
 B=require('./group_belief.cjs'),E=require('./end_action.cjs'),W=require('./group_spectrum.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),assert=require('node:assert/strict');
function inspect(h,row){
 require('./hinge.cjs').install();
 const env=S.stream(h.id),{p,cases}=H.family(h.id,env.s),out={id:h.id};
 assert.equal(h.id,row.id);
 for(const [k,label] of ['old','alternative'].entries()){
   const w=cases[k],facts=row[label],b=B.build(h.base,p,row.rules),buy=w.instrument();
   const align=row.rules.map(q=>Math.abs(P.avg(env.s.test.map(x=>W.run(q,x)*env.functions[k](x)))));
   const rule=row.rules[align.indexOf(Math.max(...align))];
   out[label]=[];
   for(const [t,rec] of facts.trace.entries()){
     const x=E.settings(p,t,p.offers[0][13])[rec.index],y=buy(x);
     assert.equal(y,rec.y);
     const g=b.next(x,y,true);
     if(![1,3,7].includes(t))continue;
     const mse=(a,X=b.X,Y=b.Y)=>P.avg(D.cold(a,X,Y,w.query).soft.map((v,j)=>(v-w.truth[j])**2));
     // Clamp topology and site, keep inferred operations, infer the rule
     // from this same evidence using the existing conditional likelihood.
     const candidates=row.rules.map(rule=>({...g,tree:w.tree,site:w.site,rule}));
     const scores=candidates.map(q=>D.estimate(q,b.X,b.Y).score);
     const shape=candidates[scores.indexOf(Math.max(...scores))];
     const known=g.site?{...g,rule}:g,both={...shape,rule};
     const fitted=mse(g);assert.equal(fitted,facts.full[out[label].length]);
     const common=a=>mse(a,p.X.concat(p.offers.slice(8)),p.y.concat(w.replies.slice(8)));
     out[label].push({fitted,shape:mse(shape),rule:mse(known),both:mse(both),
       fixed:[g,shape,known,both].map(common),exact:+(JSON.stringify(g.tree)===JSON.stringify(w.tree)&&g.site===w.site),
       correct:+(g.site!==0&&JSON.stringify(g.rule)===JSON.stringify(rule))});
   }
 }
 return out;
}
if(require.main===module){
 const sources=A.read('group_sources.jsonl');
 for(const file of process.argv.slice(2))for(const row of A.read(file))console.log(JSON.stringify(inspect(sources.find(h=>h.id===row.id),row)));
}
module.exports={inspect};
