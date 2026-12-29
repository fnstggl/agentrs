'use strict';
// Grading-only substitutions. Do not expose hidden structure or endpoints
// to the experimental policy or the deployable prediction model.
const H=require('./learn_host.cjs'),J=require('./polarity_host.cjs'),A=require('./internal_panel.cjs'),
 D=require('./learn_oracle.cjs'),P=require('./prior.cjs'),G=require('./polarity_graph.cjs'),B=require('./learn_belief.cjs'),
 {ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function block(i){
 require('./hinge.cjs').install();
 const start=Date.now(),raw=A.read('learnscore_'+i+'.jsonl'),src=A.read('learnsrc_'+i+'.jsonl');
 const records=src.map((h,j)=>{
   const {p,cases}=H.family(h.id,J.stream(h.id)),r={id:h.id};
   assert.equal(raw[j].id,h.id);
   for(const [key,w] of [['related',cases[0]],['foreign',cases[1]]]){
     const live=raw[j][key].full,offers=live.trace.map(q=>q.x),X=p.X.concat(offers),Y=p.y.concat(offers.map(w.instrument()));
     const loss=pred=>P.avg(pred.map((v,k)=>(v-w.truth[k])**2));
     const g=live.graph,models=G.compile({...h.base,p:{X:p.X,offers}},h.rule);
     const grade=(graph,trust=null)=>{
        const d=D.estimate(graph,X,Y);
        const params=trust===null?d.soft:trust?d.hard:d.half;
        return loss(D.predict(graph,params,w.query));
     };
     assert.deepEqual(Y.slice(8),live.trace.map(t=>t.response));
     assert.deepEqual(D.select(models,ar(12),Y,X).artifact,g);
     const v=r[key]={};
     v.base=grade(g);
     assert.ok(Math.abs(v.base-live.score[4].loss)<1e-10);
     v.withSite=grade({...g,site:w.site,rule:h.rule});
     v.withTree=grade({...g,tree:w.tree});
     const structure={...g,tree:w.tree,site:w.site,rule:h.rule};
     v.withBoth=grade(structure);
     v.half=grade(structure,false);
     v.hard=grade(structure,true);
     v.truthReuse=loss(D.predict(structure,D.oracle(structure,X,Y,key==='related'),w.query));
     v.knownTransfer=loss(D.predict(g,D.oracle(g,X,Y,key==='related'),w.query));
     v.zero=offers.filter(x=>x[12]===0).length;
     v.inBank=+models.some(m=>m.graph.site===w.site&&JSON.stringify(m.graph.tree)===JSON.stringify(w.tree));
     v.highest=1/(1+Math.pow(2,1-(4-v.zero)));
     if(v.zero<4&&live.score[4].reuse>v.highest+1e-10)throw Error('odds limit');
     const fake=cases[2].instrument(),other=p.y.concat(offers.map(fake)),bad=D.select(models,ar(12),other,X).artifact;
     v.cross=grade(bad);
     assert.deepEqual(D.select(models,ar(12),Y,X).artifact,g);
   }
   return r;
 });
 return {i,records,ms:Date.now()-start};
}
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(block(+i)));
module.exports={block};
