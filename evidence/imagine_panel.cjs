'use strict';
const U=require('./imagine.cjs'),F=require('./transit_panel.cjs'),P=require('./prior.cjs'),
 T=require('./temporal.cjs'),D=require('./moment_trial.cjs'),J=require('./pursue_fit.cjs'),rules=require('./imagine_rules.json');
function trial(id){
 const start=Date.now(),past=F.pastPrograms(id),next=Date.now(),memory=U.remember(past.map(v=>v.tree)),ready=Date.now();
 const env=F.environment(id,8);
 function test({p,w}){
   const c=U.compiler(p,env.ops),out={},policies={};
   function run(mem,stop,ids){
     const paid=[];
     const v=c.solve(mem,stop,ids)(i=>{
       if(!Number.isInteger(i)||i<0||i>=24||paid.includes(i)||paid.length>=4)throw Error('invalid purchase');
       paid.push(i);return w.replies[i];
     });
     if(paid.length+1!==v.trees.length)throw Error('excess');
     return v;
   }
   // Coupled rollouts. Every live policy commits before the next
   // measurement. Only the fixed four arm is guaranteed to continue.
   const decisions=x=>{
     for(const [name,m] of Object.entries(rules.models)){
       if(!(name in policies)&&J.decide(m.choices[x[0]],x))policies[name]=x[0];
     }
     return false;
   };
   out.mix=run(memory.mix,decisions);
   for(const name of Object.keys(rules.models))if(!(name in policies))policies[name]=4;
   // Check the primary agent in isolation with no access to later labels.
   const limit=policies.robust;
   const replay=U.compiler(p,env.ops).solve(memory.mix,x=>J.decide(rules.models.robust.choices[x[0]],x))(i=>{
     if(!out.mix.trace.slice(0,limit).some(t=>t[0]===i))throw Error('unpaid');
     return w.replies[i];
   });
   if(JSON.stringify(replay.trees)!==JSON.stringify(out.mix.trees.slice(0,limit+1))||
     JSON.stringify(replay.trace)!==JSON.stringify(out.mix.trace.slice(0,limit)))throw Error('prefix');
   for(const v of Object.values(out))F.grade(v,p,w,env.ops);
   return {out,policies};
 }
 const linked=test(env.linked),independent=test(env.independent);
 return {id,past,summary:memory.summary,linked,independent,times:[next-start,ready-next,Date.now()-ready]};
}
module.exports={trial};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(trial(+id)));
