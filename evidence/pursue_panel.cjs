'use strict';
const U=require('./pursue.cjs'),F=require('./transit_panel.cjs'),P=require('./prior.cjs'),
 T=require('./temporal.cjs'),D=require('./moment_trial.cjs'),J=require('./pursue_fit.cjs'),rules=require('./pursue_rules.json');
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
   for(const a of ['empty','flex','perm','mix'])out[a]=run(memory[a]);
   out.forced=run(memory.mix,undefined,out.empty.trace.map(t=>t[0]));
   for(const [name,m] of Object.entries(rules.models)){
     const v=run(memory.mix,x=>J.decide(m.choices[x[0]],x)),n=v.trace.length;
     if(JSON.stringify(v.trace)!==JSON.stringify(out.mix.trace.slice(0,n))||
       JSON.stringify(v.trees)!==JSON.stringify(out.mix.trees.slice(0,n+1)))throw Error('prefix');
     policies[name]=n;
   }
   for(const v of Object.values(out))F.grade(v,p,w,env.ops);
   return {out,policies};
 }
 const linked=test(env.linked),independent=test(env.independent);
 return {id,past,summary:memory.summary,linked,independent,times:[next-start,ready-next,Date.now()-ready]};
}
module.exports={trial};
if(require.main===module)for(const id of process.argv.slice(2))console.log(JSON.stringify(trial(+id)));
