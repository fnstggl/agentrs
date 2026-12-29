'use strict';
const H=require('./overlap_host.cjs'),J=require('./polarity_host.cjs'),D=require('./orientation.cjs'),
 G=require('./polarity_graph.cjs'),P=require('./prior.cjs');
function verify(h,row){
 require('./hinge.cjs').install();
 const ctx=J.stream(h.id),{p,cases}=H.family(h.id,ctx),models=G.compile({...h.base,p},h.rule);
 const check=(v)=>{if(!v)throw Error('audit '+h.id)};
 check(row.id===h.id&&models.length===row.candidates);
 check(new Set([...ctx.test]).size===1024);
 check(new Set([...p.offers,...cases[0].query].map(x=>x[13])).size===120);
 const seq=n=>Array.from({length:n},(_,i)=>i);
 const full=seq(24),sets=[full.slice(0,8),full.slice(8,16)];
 let readings=0;
 for(const [key,j] of [['related',0],['foreign',1]]){
   const target=cases[j],a=row[key];
   for(const [i,ids] of sets.entries()){
     for(const t of [j,j+2,j]){
       // Recompute only the winner using raw inputs, no cached design matrix.
       const X=p.X.concat(ids.map(k=>p.offers[k])),Y=p.y.concat(ids.map(k=>cases[t].replies[k]));
       let high=-Infinity,chosen=-1;
       for(let k=0;k<models.length;k++){
         const g=models[k].graph;
         const v=D.estimate(g,X,Y).score+Math.log(g.site?.85/3:.15);
         if(v>high){chosen=k;high=v}
       }
       check(chosen===a[t===j?'best':'cross'][i][0]);
     }
     for(const label of ['best','cross','near','crossNear','keep']){
       const [id,...values]=a[label][i];
       for(const [q,set] of [ids,sets[1-i],full].entries()){
         const truth=target.truth,graph=models[id].graph;
         const y=D.cold(graph,p.X.concat(set.map(k=>p.offers[k])),p.y.concat(set.map(k=>target.replies[k])),target.query).soft;
         check(Math.abs(P.avg(y.map((v,k)=>(v-truth[k])**2))-values[q])<1e-10);readings++;
       }
     }
   }
 }
 return {id:h.id,readings};
}
if(require.main===module){
 const fs=require('node:fs'),rows=require('./overlap_data.json');
 for(const n of [0,7,24,31]){
   const h=JSON.parse(fs.readFileSync('learnsrc_'+n+'.jsonl','utf8').split('\n')[0]);
   console.log(JSON.stringify(verify(h,rows.find(v=>v.id===h.id))));
 }
}
module.exports={verify};
