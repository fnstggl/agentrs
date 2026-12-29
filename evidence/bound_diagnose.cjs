'use strict';
// Post hoc evaluation only. Host identities and true wiring are used
// here and never in the decision routine. Compare identical actions.
const A=require('./internal_panel.cjs'),H=require('./bound_host.cjs'),S=require('./group_stream.cjs'),
 W=require('./group_spectrum.cjs'),D=require('./orientation.cjs'),P=require('./prior.cjs'),assert=require('node:assert/strict');
function analyze(h,row){
 require('./hinge.cjs').install();assert.equal(h.id,row.id);
 const env=S.stream(h.id),{p,cases}=H.family(h.id,env.s),out={id:h.id};
 const addr=p.offers.slice(0,2).map(x=>x[13]);
 const contrast=fn=>fn(addr[0])*fn(addr[1]);
 out.distinct=+(contrast(env.s.hidden)!==contrast(env.s.other));
 out.detected=+(contrast(x=>W.run(row.rules[0],x))!==contrast(x=>W.run(row.rules[1],x)));
 const result=[];
 for(const [j,{trace,graph}] of row.log.slice(0,2).entries()){
   const w=cases[j],X=p.X.concat(trace.map(q=>q.x)),Y=p.y.concat(trace.map(q=>q.y));
   const [tree,site,idx]=graph;
   const g={tree,site,ops:[h.base.smooth,h.base.models.full],rule:site?row.rules[idx]:[]};
   // Compare both stored switch functions on unseen addresses up to global orientation.
   const align=row.rules.map(q=>Math.abs(P.avg(env.s.test.map(x=>W.run(q,x)*env.functions[j](x)))));
   const rule=row.rules[align.indexOf(Math.max(...align))];
   const pool=row.rules.map(rule=>({...g,site:w.site,tree:w.tree,rule}));
   const log=pool.map(q=>D.estimate(q,X,Y).score),shape=pool[+(log[1]>log[0])];
   const mse=(q,x,y)=>P.avg(D.cold(q,x,y,w.query).soft.map((v,i)=>(v-w.truth[i])**2));
   const grades=[g,shape,site?{...g,rule}:g,{...shape,rule}].map(q=>[mse(q,X,Y),mse(q,p.X.concat(p.offers.slice(8)),p.y.concat(w.replies.slice(8)))]);
   assert.deepEqual(grades[0],row.arms[j].joint.slice(0,2));
   const active=trace.every(({x})=>x[12]!==0);
   result.push({grades,active,margin:Math.abs(log[1]-log[0]),agreement:Math.max(...align)});
 }
 return {...out,result};
}
function summarize(rows){
 const ans={n:rows.length};
 for(const k of ['all','ambiguous','zero','available','recognized','informative']){
   const q=rows.flatMap(r=>r.result.filter(v=>({all:true,ambiguous:!r.distinct,zero:!v.active,available:r.distinct&&v.active,recognized:r.detected&&v.active,informative:v.margin>1e-8})[k]));
   ans[k]={n:q.length,grades:[0,1,2,3].map(i=>[0,1].map(j=>P.avg(q.map(v=>v.grades[i][j]))))};
 }
 return ans;
}
const sources=A.read('bound_sources.jsonl');
const rows=process.argv.slice(2).flatMap(f=>A.read(f)).map(row=>analyze(sources.find(h=>h.id===row.id),row));
console.log(JSON.stringify([summarize(rows.slice(0,64)),summarize(rows.slice(64))],null,1));
