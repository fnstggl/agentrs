'use strict';
// Replay a single replacement at each step. Hold the policy on all other
// steps fixed, recomputing their beliefs on the resulting interventions.
const H=require('./end_host.cjs'),J=require('./polarity_host.cjs'),B=require('./density_belief.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),E=require('./end_action.cjs'),
 A=require('./internal_panel.cjs'),assert=require('node:assert/strict'),W=require('./end_weights.json').policies;
const records=require('./temporal.cjs').ar(8,i=>A.read('end_data_'+i+'.jsonl')).flat();
function inspect(h){
 require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id)),out={id:h.id},record=records.find(v=>v.id===h.id);
 for(const [i,name] of ['related','foreign'].entries()){
   const w=cases[i],b=B.build(h,p),buy=w.instrument(),sets=[],prefix=[],row=out[name]=[];
   for(let t=0;t<4;t++){
     const proposals=E.pool(b,p,t,h.id),best=k=>E.pick(proposals,k,t);
     const idx=best('wire');assert.equal(idx,record[name].wire[6][t]);
     sets.push(proposals);prefix.push(idx);
     const x=proposals[idx].x;b.next(x,buy(x),true);
   }
   for(let t=0;t<4;t++){
     const items=sets[t],cached=new Map(),result=[];
     const choices=['wire',W.end,W.instant,'clean'];
     for(const policy of choices){
        const index=E.pick(items,policy,t);
        if(!cached.has(index)){
          const a=B.build(h,p),pay=w.instrument();let graph;
          for(let k=0;k<4;k++){
            const offered=k<=t?sets[k]:E.pool(a,p,k,h.id);
            const ix=k===t?index:k<t?prefix[k]:E.pick(offered,'wire',k);
            const x=offered[ix].x;graph=a.next(x,pay(x),true);
          }
          const loss=P.avg(D.cold(graph,a.X,a.Y,w.query).soft.map((v,k)=>(v-w.truth[k])**2));
          const exact=+(JSON.stringify([graph.tree,graph.site])===JSON.stringify([w.tree,w.site]));
          const q=items[index];
          cached.set(index,[loss,exact,index,q.f[1],q.f[2],q.f[9],q.f[0]]);
        }
        result.push(cached.get(index));
     }
     assert.equal(result[0][0],record[name].wire[1]);
     if(t===3)assert.deepEqual(result[1],result[2]);
     row.push(result);
   }
 }
 return out;
}
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(inspect(h)));
