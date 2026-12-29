'use strict';
const B=require('./group_belief.cjs'),V=require('./bound_plan.cjs'),D=require('./orientation.cjs'),
 E=require('./end_action.cjs'),P=require('./prior.cjs'),assert=require('node:assert/strict');
function run(base,p,rules,buy,mode,seed,first){
 const b=B.build(base,p,rules),trace=[];
 const shot=(x,forecast)=>{
   const y=buy(x);trace.push({x,forecast,y});return b.next(x,y,true);
 };
 const sim=()=>V.simulate(b,p);
 if(!first)first=V.search(sim(),p,0,seed,mode);
 shot(first.x,first.forecast);
 let choice;
 if(mode==='fixed')choice={x:first.y,forecast:first.other};
 else if(mode==='forecast'){
   const guess=B.build(base,p,rules);guess.next(first.x,first.forecast[0],true);
   choice=V.search(V.simulate(guess,p),p,1,seed,mode,first.y);
 }else choice=V.search(sim(),p,1,seed,mode,first.y);
 const g=shot(choice.x,choice.forecast);
 return {g,trace,first};
}
function grade(p,w,rules,run){
 const {g,trace}=run;
 const loss=(X,Y)=>P.avg(D.cold(g,p.X.concat(X),p.y.concat(Y),w.query).soft.map((v,j)=>(v-w.truth[j])**2));
 return [loss(trace.map(v=>v.x),trace.map(v=>v.y)),loss(p.offers.slice(8),w.replies.slice(8)),+(JSON.stringify(g.tree)===JSON.stringify(w.tree)&&g.site===w.site),...trace.map(v=>Math.abs(v.x[12]))];
}
function cases(h,row,H,change){
 const m=require('./group_stream.cjs').stream(h.id),src=m.s.test.slice(430,438);
 const j=change?V.chooseAddress(row.rules,src):1,test=m.s.test.slice();
 [test[431],test[430+j]]=[test[430+j],test[431]];
 const {p,cases}=H.family(h.id,{...m.s,test});
 const worlds=[cases[0],cases[1],H.family(h.id,{...m.s,test,other:m.functions[2]}).cases[1]];
 return {p,worlds,j,seed:src[0],twins:[cases[2],cases[3],H.family(h.id,{...m.s,test,other:m.functions[2]}).cases[3]]};
}
module.exports={run,grade,cases};
