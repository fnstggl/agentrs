'use strict';
// Diagnostic only. Re-execute each graph with the other's operation, keeping
// purchases and graph fixed. No oracle structure enters training or action.
const F=require('./transit_panel.cjs'),Z=require('./probe_panel.cjs'),J=require('./probe.cjs'),
  W=require('./tied.cjs'),R=require('./revision.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs');
function cross(h){
 const {i,g}=F.indices(h.id)[8],switching=Z.switchPart(i),m=J.infer(h.past.map(v=>W.world(v.i).practice[0]));
 const known=T.bind(g,F.clock(h.id)(g));
 function one(k){
   const a=Z.world(h.id,k==='shifted'),full=R.surface(a.reference()).p,arms=h[k].arms;
   const v=J.run(m,'adapt',a.meter()),z={};
   function evalPath(run,model,trees=run.trees){
     const f={trace:run.trace,trees};
     F.grade(f,a.p,a.w,[model,switching]);
     return [P.avg(f.loss),f.loss[4],f.refits[4]];
   }
   for(const n of [5,8]){
     const run=arms['adapt'+n],model=v.models[n-1];
     z[n]={short:evalPath(run,model),full:evalPath(arms.full,full),
       giveFull:evalPath(run,full),giveShort:evalPath(arms.full,model),
       lockedShort:evalPath(run,model,run.trees.map(()=>known)),
       lockedFull:evalPath(run,full,run.trees.map(()=>known)),
       shared:run.trees.map((t,j)=>+(JSON.stringify(t)===JSON.stringify(arms.full.trees[j]))),
       lastExact:+(JSON.stringify(run.trees[4])===JSON.stringify(known)),
       fullExact:+(JSON.stringify(arms.full.trees[4])===JSON.stringify(known))};
     if(Math.abs(z[n].short[0]-P.avg(run.loss))>1e-10||Math.abs(z[n].full[0]-P.avg(arms.full.loss))>1e-10)throw Error('divergent');
   }
   return z;
 }
 return {id:h.id,linked:one('linked'),shifted:one('shifted')};
}
if(require.main===module)for(const file of process.argv.slice(2))
 for(const line of require('fs').readFileSync(file,'utf8').trim().split('\n'))console.log(JSON.stringify(cross(JSON.parse(line))));
