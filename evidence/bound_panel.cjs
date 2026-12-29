'use strict';
const A=require('./internal_panel.cjs'),T=require('./bound_trial.cjs'),H=require('./bound_host.cjs'),
 E=require('./end_action.cjs'),P=require('./prior.cjs'),B=require('./group_belief.cjs'),
 S=require('./group_stream.cjs'),L=require('./group_learn.cjs'),{ar}=require('./temporal.cjs'),
 assert=require('node:assert/strict');
function prior(base,p,rules,buy,mode,seed){
 const b=B.build(base,p,rules),trace=[],out=[];
 for(let t=0;t<(mode==='group'?4:2);t++){
   let x=p.offers[t],forecast=null;
   if(mode!=='passive'){
     const items=E.pool(b,p,t,seed);
     let i;
     if(mode==='blind'){
       const w=require('./learn_weights.json').blind[t===0?0:1];
       const scores=items.map(({x})=>{
         const dif=ar(4,i=>Math.max(x[i],x[i+4],x[i+8])-Math.min(x[i],x[i+4],x[i+8]));
         const f=[Math.abs(x[12]),Math.min(...dif),Math.max(...dif),P.avg(dif),Math.abs(x[12])<1e-8?1:0,P.avg(x.slice(0,12).map(Math.abs))];
         return w.reduce((s,v,j)=>s+v*f[j],0);
       });
       i=scores.indexOf(Math.max(...scores));
     }else i=E.pick(items,'clean',t);
     x=items[i].x;forecast=[items[i].mu,...items[i].split];
   }
   const y=buy(x);trace.push({x,forecast,y});
   const g=b.next(x,y,true);
   if(t===1||t===3)out.push({g,trace:trace.slice()});
 }
 return out;
}
function replay(base,p,rules,buy,trace){
 const b=B.build(base,p,rules);let g;
 for(const {x} of trace)g=b.next(x,buy(x),true);
 return {g,trace};
}
function trial(h){
 require('./hinge.cjs').install();
 const start=performance.now(),rules=L.grow(S.stream(h.id).observations).rules;
 const out={id:h.id,rules,learnMs:performance.now()-start,times:{},arms:[],log:[]};
 const {p,worlds,seed,twins}=T.cases(h,{rules},H,false);
 const timed=(k,fn)=>{const t=performance.now(),r=fn();out.times[k]=(out.times[k]||0)+performance.now()-t;return r};
 for(const [i,w] of worlds.entries()){
   const row={};out.arms.push(row);
   const grade=r=>T.grade(p,w,rules,r).slice(0,3);
   const current=timed('joint',()=>T.run(h.base,p,rules,w.instrument(),'conditional',seed));
   const {first,g,trace}=current;
   row.joint=grade(current);
   out.log.push({trace,second:first.y,graph:[g.tree,g.site,rules.findIndex(r=>JSON.stringify(g.rule)===JSON.stringify(r))]});
   for(const k of ['matched','total','fixed','forecast']){
     const r=timed(k,()=>T.run(h.base,p,rules,w.instrument(),k,seed,['fixed','forecast'].includes(k)?first:null));
     row[k]=grade(r);
   }
   for(const k of ['group','blind','passive']){
     const r=timed(k,()=>prior(h.base,p,rules,w.instrument(),k,seed));
     row[k]=grade(r[0]);if(r[1])row.four=grade(r[1]);
   }
   // Hold both actions and all refit labels fixed. Change selection replies only.
   row.timing=grade(replay(h.base,p,rules,twins[i].instrument(),trace));
   row.switch=grade(replay(h.base,p,rules,worlds[i===0?1:0].instrument(),trace));
   assert.deepEqual(replay(h.base,p,rules,w.instrument(),trace).g,g);
   assert.deepEqual(trace[0].x,out.log[0].trace[0].x);
 }
 out.ms=performance.now()-start;return out;
}
module.exports={trial,prior,replay};
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h)));
