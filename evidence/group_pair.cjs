'use strict';
// Post hoc interface experiment. Swap two PUBLIC offer addresses before
// receiving either response. Keep sensor coordinates and noise fixed.
// Compare a new setting with the same relative sign to one with a
// different relative sign. The evaluator alone knows the true programs.
const A=require('./internal_panel.cjs'),H=require('./group_host.cjs'),S=require('./group_stream.cjs'),
 W=require('./group_spectrum.cjs'),B=require('./group_belief.cjs'),E=require('./end_action.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),assert=require('node:assert/strict');
function decide(rules,addresses){
 const rel=x=>W.run(rules[0],x)*W.run(rules[1],x);
 const z=addresses.map(rel);
 const order=s=>{const j=z.findIndex((t,i)=>i>0&&t===s);return j<0?1:j};
 return {same:order(z[0]),different:order(-z[0]),base:1};
}
function trial(h,row){
 assert.equal(h.id,row.id);require('./hinge.cjs').install();
 const m=S.stream(h.id),src=m.s.test.slice(430,438),choice=decide(row.rules,src);
 const out={id:h.id,choice};
 const lookup=new Map();
 for(const [name,j] of Object.entries(choice)){
    if(!lookup.has(j)){
       const test=m.s.test.slice();
       [test[431],test[430+j]]=[test[430+j],test[431]];
       const {p,cases}=H.family(h.id,{...m.s,test});
       const worlds=[cases[0],cases[1],H.family(h.id,{...m.s,test,other:m.functions[2]}).cases[1]];
       const conflict=+(m.s.hidden(src[0])*m.s.other(src[0])!==m.s.hidden(src[j])*m.s.other(src[j]));
       const arr=worlds.map((w,k)=>{
          const old=row[['old','alternative','unrelated'][k]];
          const b=B.build(h.base,p,row.rules),buy=w.instrument();
          let g;const count=[];
          for(let t=0;t<2;t++){
             const x=E.settings(p,t,src[0])[old.trace[t].index],y=buy(x);
             if(j===1||t===0)assert.equal(y,old.trace[t].y);
             count.push(+(Math.abs(x[12])>1e-8));g=b.next(x,y,true);
          }
          const fit=(X,Y)=>P.avg(D.cold(g,X,Y,w.query).soft.map((z,i)=>(z-w.truth[i])**2));
          const l=fit(b.X,b.Y);
          if(j===1)assert.equal(l,old.full[0]);
          const common=fit(p.X.concat(p.offers.slice(8)),p.y.concat(w.replies.slice(8)));
          return [l,common,conflict*count[0]*count[1],+(JSON.stringify(g.tree)===JSON.stringify(w.tree)&&g.site===w.site)];
       });
       lookup.set(j,{conflict,arr});
    }
    out[name]=lookup.get(j);
 }
 return out;
}
if(require.main===module){
 const sources=A.read('group_sources.jsonl');
 for(const file of process.argv.slice(2))for(const row of A.read(file))console.log(JSON.stringify(trial(sources.find(h=>h.id===row.id),row)));
}
module.exports={trial,decide};
