'use strict';
// Separate evaluation pass. Validate acquisition before calculating effects.
const T=require('./trial'),H=require('./host'),V=require('./vm');
function must(b){if(!b)throw Error('invalid receipt')}
function equal(a,b){return JSON.stringify(a)===JSON.stringify(b)}
function inspect(r){
 const f=H.service(r.block,r.k);
 const tape=H.tape(r.block);
 must(equal(r.initial,tape.slice(0,8).map(w=>[w,f(w)])));
 must(equal(r.late,tape.slice(16).map(w=>[w,f(w)])));
 let opportunities=0,correct=0,commissions=0;
 for(let [name,a] of Object.entries(r.arms)){
  let seen=[...r.initial];
  must(a.log.length===8);
  for(let [e,y] of a.log){
   must(y===f(e.w)&&y.length===12);
   must(e.before===V.runner(V.compile(e.model))(e.w));
   const archived=name==='frozen'?r.initial:seen;
   const old=H.history(archived,1);
   must(e.oldConsistent===(old.loss===0));
   for(let alt of e.alternatives){
    const {k,t,v,pred}=alt;
    const graph={...e.model,edits:[...e.model.edits,[k,v]]};
    const run=V.runner(V.compile(graph));
    must(pred===run(e.w)&&pred[t]!==e.before[t]);
    must(t>0&&6*Number(e.w[t-1])+Number(e.w[t])===k);
    let previous=[];
    for(let [word,reply] of archived){
     if(e.oldConsistent)must(run(word)===reply);
     for(let j=1;j<word.length;j++)if(6*Number(word[j-1])+Number(word[j])===k)previous.push(reply[j]);
    }
    must(previous.length>0&&previous.every(x=>x===e.before[t]));
    if(e.oldConsistent&&name==='live'){
     opportunities++;
     if(pred[t]===y[t])correct++;
     if(pred===y)commissions++;
    }
   }
   seen.push([e.w,y]);
  }
  must(new Set([...seen,...r.late].map(z=>z[0])).size===32);
 }
 const result=T.report(r);
 const first=result.hits[0];
 const same=!!first&&r.arms.live.lock.edits.some(([k,v])=>k===first.key&&
   r.arms.live.log[first.turn][0].alternatives.some(t=>t.k===k&&v===t.v));
 const effect=!!first&&first.survived&&[16,32].every(n=>result.grades[n].live.whole>result.grades[n].cut.whole);
 return {...result,opportunities,correct,commissions,same,effect};
}
function sum(list){
 const summary=[];
 for(let k=0;k<4;k++){
  const cases=list.filter(r=>r.k===k);
  must(cases.length===8&&cases.every((c,i)=>c.block===i+201));
  let add=f=>cases.reduce((s,z)=>s+Number(f(z)),0);
  const stats={k,consistent:add(x=>!x.oldLoss),any:add(x=>x.hits.length>0),positive:add(x=>x.effect),
    strict:add(x=>x.strict),same:add(x=>x.same),strictSame:add(x=>x.strict&&x.same),
    proposals:add(x=>x.opportunities),confirmed:add(x=>x.correct),full:add(x=>x.commissions),
    unsupported:add(x=>x.unsupported.length),scores:{}};
  for(let n of [16,32]){
   const scores=stats.scores[n]={};
   for(let m of Object.keys(cases[0].grades[n])){
    const value=f=>add(x=>x.grades[n][m][f]);
    scores[m]=[value('whole'),value('bits'),value('final')];
   }
  }
  summary.push(stats);
 }
 return summary;
}
module.exports={inspect,sum};
