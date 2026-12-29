'use strict';
const H=require('./end_host.cjs'),J=require('./polarity_host.cjs'),B=require('./density_belief.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),L=require('./learn_action.cjs'),E=require('./end_action.cjs'),
 A=require('./internal_panel.cjs'),C=require('./density.cjs'),assert=require('node:assert/strict');
const key=g=>JSON.stringify([g.tree,g.site]);
function run(h,p,buy,policy){
 const b=B.build(h,p),plan=policy.guess?B.build(h,p):b;
 const actions=[],trace=[],graphs=[];
 for(let t=0;t<(policy==='passive'?8:4);t++){
   let action,ix=-1;
   if(policy==='passive')action={x:p.offers[t]};
   else if(policy==='local'||policy==='priorBlind'||policy==='direct')action=L.design(L.evaluate(b,p),p,t,policy==='local'?'wire':require('./learn_weights.json')[policy==='direct'?'full':'blind'],923133+717*h.id+123*t);
   else{
     const pool=E.pool(plan,p,t,h.id);
     ix=E.pick(pool,policy.guess||policy,t);action=pool[ix];
   }
   const {x,mu,spread,split}=action;
   const prediction=[ix,mu,spread,split];
   const y=buy(x);actions.push(x);trace.push([...prediction,y]);
   if(plan!==b)plan.next(x,mu,true);
   graphs.push(JSON.parse(JSON.stringify(b.next(x,y,true))));
 }
 return {actions,trace,graphs,X:b.X,Y:b.Y};
}
function trial(h,policies){
 require('./hinge.cjs').install();
 const start=Date.now(),{p,cases}=H.family(h.id,J.stream(h.id)),out={id:h.id};
 for(const [i,name] of ['related','foreign'].entries()){
   const w=cases[i],record=out[name]={},list=new Map();
   const arms={...policies,guess:{guess:policies.end},wire:'wire',clean:'clean',hybrid:'hybrid',impact:'impact',variance:'variance',passive:'passive',local:'local',priorBlind:'priorBlind',direct:'direct'};
   for(const [k,policy] of Object.entries(arms)){
     const {actions,trace,graphs,X,Y}=run(h,p,w.instrument(),policy);
     const grade=(g,x,y)=>P.avg(D.cold(g,x,y,w.query).soft.map((v,j)=>(v-w.truth[j])**2));
     const fit=(g,n)=>n===32?grade(g,X.slice(0,12).concat(p.offers.slice(4)),Y.slice(0,12).concat(w.replies.slice(4))):
        grade(g,X.slice(0,n),Y.slice(0,n));
     const g=graphs[3],id=key(g);
     if(!list.has(id))list.set(id,list.size);
     // The 28 row fit discards every adaptively bought row.
     const v=record[k]=[fit(graphs[1],10),fit(g,12),fit(g,32),grade(g,p.X.concat(p.offers.slice(4)),p.y.concat(w.replies.slice(4))),
       +(id===key(w)),list.get(id),trace.slice(0,4).map(t=>t[0])];
     if(k==='passive')v.push(fit(graphs[7],16),fit(graphs[7],32));
     if(k==='end'){
        const read=C.read(h,p,actions,Y.slice(8));
        assert.equal(id,key(read.bank[read.corrected].graph));
        const twin=cases[i+2].instrument(),cross=C.read(h,p,actions,actions.map(x=>twin(x)));
        const cg=cross.bank[cross.corrected].graph;
        const all=C.read(h,p,actions.concat(p.offers.slice(4)),Y.slice(8).concat(w.replies.slice(4)));
        v.push(fit(cg,12),fit(cg,32),fit(all.bank[all.corrected].graph,32),[g.tree,g.site],trace);
     }
   }
 }
 assert.equal(out.related.end[6][0],out.foreign.end[6][0]);
 out.ms=Date.now()-start;
 return out;
}
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h,require('./end_weights.json').policies)));
module.exports={run,trial};
