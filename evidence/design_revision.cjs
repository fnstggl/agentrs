'use strict';
// After opening the two panels, separate structural revisions by which
// part of the hypothesis can change. Hold all observations fixed.
const D=require('./orientation.cjs'),G=require('./polarity_graph.cjs'),A=require('./internal_panel.cjs'),
 J=require('./polarity_host.cjs'),H=require('./design_host.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function run(block){
 const start=Date.now();require('./hinge.cjs').install();
 const study=block<24?'design':'repeat',i=block%24;
 const src=A.read(study+'_src_'+i+'.jsonl'),data=A.read(study+'_raw_'+i+'.jsonl');
 const out=[];
 for(const [j,h] of src.entries()){
   const {p,cases}=H.family(h.id,J.stream(h.id));
   const item={id:h.id};
   for(const [kind,w] of [['related',cases[0]],['foreign',cases[1]]]){
     const original=data[j][kind].wire;
     const offers=original.trace.map(q=>q.x).concat(w.follow);
     const X=p.X.concat(offers),Y=p.y.concat(offers.slice(0,2).map(w.instrument()),w.followY);
     const m=G.compile({...h.base,p:{X:p.X,offers}},h.rule);
     const rank=n=>D.select(m,ar(n),Y.slice(0,n),X);
     const first=rank(10),g=first.artifact,tree=JSON.stringify(g.tree);
     const loss=(q,n)=>{
       const v=D.cold(q,X.slice(0,n),Y.slice(0,n),w.query);
       return P.avg(v.soft.map((x,i)=>(x-w.truth[i])**2));
     };
     if(Math.abs(loss(g,32)-original.refit)>1e-10)throw Error('mismatch');
     const odds=D.estimate(g,X.slice(0,10),Y.slice(0,10)).prob;
     if(!original.intensity&&Math.abs(odds-.5)>1e-10)throw Error('asymmetry');
     const scores=item[kind]={zero:!original.intensity,p:odds};
     for(const n of [12,16]){
       const d=rank(n),scoresAt=scores[n]={};
       function best(test){
         let id=-1;
         for(let k=0;k<m.length;k++)if(test(m[k].graph)&&(id<0||d.weights[k]>d.weights[id]))id=k;
         return m[id].graph;
       }
       const methods={freeze:g,site:best(q=>JSON.stringify(q.tree)===tree),wiring:best(q=>q.site===g.site),both:d.artifact};
       for(const [name,q] of Object.entries(methods))scoresAt[name]=[loss(q,n),loss(q,32)];
     }
   }
   out.push(item);
 }
 return {block,out,ms:Date.now()-start};
}
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(run(+i)));
module.exports={run};
