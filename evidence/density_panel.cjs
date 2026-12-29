'use strict';
const H=require('./overlap_host.cjs'),J=require('./polarity_host.cjs'),D=require('./orientation.cjs'),
 C=require('./density.cjs'),P=require('./prior.cjs');
const key=g=>JSON.stringify([g.tree,g.site]);
function trial(h){
 require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id));
 const result={id:h.id};
 for(const [name,w] of [['related',cases[0]],['foreign',cases[1]]]){
   const raw=C.read(h,p,p.offers,w.replies),{bank,scales,previous,corrected}=raw;
   const target=bank.findIndex(m=>key(m.graph)===key(w));
   const predict=(i,n)=>{
     const g=JSON.parse(JSON.stringify(bank[i].graph));
     const f=D.estimate(g,p.X.concat(p.offers.slice(0,n)),p.y.concat(w.replies.slice(0,n)));
     return D.predict(g,f.soft,w.query);
   };
   const loss=y=>P.avg(y.map((v,j)=>(w.truth[j]-v)**2));
   const scores={};
   for(const i of new Set([previous,corrected]))scores[i]=loss(predict(i,24));
   result[name]={previous,corrected,target,lossOld:scores[previous],lossNew:scores[corrected],
     scales:[scales[previous],scales[corrected]],oldLogOdds:raw.old[previous]-raw.old[corrected],
     newLogOdds:raw.proper[corrected]-raw.proper[previous],oldMass:raw.before[target]??0,newMass:raw.weights[target]??0};
 }
 return result;
}
if(require.main===module){
 const fs=require('node:fs');
 for(const n of process.argv.slice(2))for(const s of fs.readFileSync(n,'utf8').trim().split('\n'))console.log(JSON.stringify(trial(JSON.parse(s))));
}
module.exports={trial};
