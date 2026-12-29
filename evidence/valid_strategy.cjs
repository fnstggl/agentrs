'use strict';
// Address IDs and strength are controllable. No recipient type, test outputs,
// task generator, or history index enters any choice.
const W=require('./group_spectrum.cjs'),V=require('./bound_plan.cjs'),B=require('./group_belief.cjs'),
 C=require('./bound_third.cjs'),P=require('./prior.cjs'),D=require('./orientation.cjs'),U=require('./valid_free.cjs');
function next(rules,p,third){
 const sign=(r,x)=>W.run(r,x[13])*W.run(r,third.x[13]);
 const pool=p.offers.slice(2,8).filter(x=>x[13]!==third.x[13]);
 const j=pool.findIndex(x=>sign(rules[0],x)===sign(rules[1],x));
 const a=pool[Math.max(0,j)],x=third.x.slice();
 x[12]*=sign(rules[0],a);x[13]=a[13];
 return {x,possible:j>=0,expected:third.y};
}
function state(base,p,rules,trace){
 const b=B.build(base,p,rules);
 for(const {x,y} of trace)b.next(x,y,true);
 return b;
}
function score(g,p,trace,Q){
 const X=p.X.concat(trace.map(r=>r.x)),Y=p.y.concat(trace.map(r=>r.y));
 const d=U.refit(g,X,Y);
 const calc=k=>D.predict(g,d[k],Q);
 return {prob:d.prob,soft:calc('soft'),free:calc('free')};
}
// Two different addresses are an exact null intervention if both learned
// rules predict the same product of strength and sign on the two probes.
function audit(pair,y){
 return pair.possible&&Math.abs(pair.expected-y)>3*Math.SQRT2*.03;
}
function propose(base,p,rules,trace){
 const b=state(base,p,rules,trace);
 return C.design(b,p,rules,trace);
}
function follow(base,p,rules,trace){
 const b=state(base,p,rules,trace),t=trace[2],pair=next(rules,p,t);
 const pool=p.offers.slice(2,8).filter(x=>x[13]!==t.x[13]);
 const pick=pool[0],r=P.rng(273195+p.offers[0][13]);
 const sim=V.simulate(b,p,48);
 let best=null,regular=null;
 for(let j=0;j<48;j++){
   const setting=j<8?p.X[j].slice(0,12):j<24?p.offers[j].slice(0,12):Array.from({length:12},()=>r()*2-1);
   for(const [k,id] of [pick[13],pair.x[13]].entries()){
     const x=setting.concat(j%2?1:-1,id),m=sim.model(x);
     const a={x,forecast:m.forecast,risk:sim.risk(m,null,'conditional')};
     if(!k&&(!regular||a.risk<regular.risk))regular=a;
     if(!best||a.risk<best.risk)best=a;
   }
 }
 return {pair,best,regular,b};
}
module.exports={next,state,score,audit,propose,follow};
