'use strict';
// Batch scoring from stored measurements, no sequential planner.
// Recompute the independent-sign readout via marginalizing both
// possible signs at each reading for all gain and offset particles.
const S=require('./group_stream.cjs'),H=require('./valid_host.cjs'),A=require('./internal_panel.cjs'),
 R=require('./density.cjs'),P=require('./prior.cjs'),G=require('./polarity_graph.cjs'),
 E=require('./motif_engine.cjs'),D=require('./orientation.cjs'),W=require('./group_spectrum.cjs'),
 assert=require('node:assert/strict');
function independent(g,X,Y,Q){
 const z=X.slice(0,8).map(x=>G.run(g,x,0)),f=E.affine(z,Y.slice(0,8));
 const inputs=g.site?E.levels:[0],nodes=[-Math.sqrt(3),0,Math.sqrt(3)];
 const band=Math.sqrt((.016+f.err)/11),avg=P.avg(z);
 const mass=inputs.map(()=>0);let intercept=0,total=0;
 for(const u of nodes)for(const v of nodes)for(const [i,t] of inputs.entries()){
   const a=f.a+band*u/Math.sqrt(f.d),b=f.b-(a-f.a)*avg+band*v/Math.sqrt(8);
   let w=(u?1:4)*(v?1:4);
   for(let j=8;j<X.length;j++){
     const prob=q=>(1+((Y[j]-b-a*G.run(g,X[j],q))/band)**2/4)**(-2.5);
     w*=(prob(t)+prob(-t))/2;
   }
   mass[i]+=w*a;intercept+=w*b;total+=w;
 }
 return Q.map(x=>(intercept+inputs.reduce((s,t,i)=>s+mass[i]*(G.run(g,x,t)+G.run(g,x,-t))/2,0))/total);
}
function verify(h,row){
 require('./hinge.cjs').install();assert.equal(row.id,h.id);
 const env=S.stream(h.id),{p,cases}=H.family(h.id,env.s);
 const worlds=[cases[0],cases[1],H.family(h.id,{...env.s,other:env.functions[2]}).cases[1]];
 const checks=[];
 for(const [i,w] of worlds.entries()){
   const r=row.logs[i],a=row.arms[i],x=r.trace.map(q=>q.x).concat([r.third.x,r.pair.x]),y=x.map(w.instrument());
   assert.deepEqual(y,r.trace.map(q=>q.y).concat(r.third.y,r.fourth));
   assert.equal(new Set(x.map(q=>q[13])).size,4);
   assert.deepEqual(x[2].slice(0,12),x[3].slice(0,12));
   const preserved=fn=>x[2][12]*fn(x[2][13])===x[3][12]*fn(x[3][13]);
   if(r.pair.possible)assert.ok(row.rules.every(rule=>preserved(j=>W.run(rule,j))));
   assert.equal(r.reject,r.pair.possible&&(y[2]-y[3])**2>18*.03**2);
   const bank=row.rules.map(rule=>R.read({base:h.base,rule},p,x,y));
   const peak=Math.max(...bank.flatMap(q=>q.proper));
   const mass=bank[0].proper.map((_,j)=>bank.reduce((s,q)=>s+Math.exp(q.proper[j]-peak),0));
   const k=bank[0].bank.findIndex(q=>JSON.stringify([q.graph.tree,q.graph.site])===JSON.stringify(r.graph.slice(0,2)));
   assert.ok(k>=0&&Math.max(...mass)-mass[k]<1e-8);
   const chosen=Math.max(0,r.graph[2]),g=bank[chosen].bank[k].graph;
   assert.ok(bank[1-chosen].proper[k]-bank[chosen].proper[k]<1e-8);
   const mse=pred=>P.avg(pred.map((v,t)=>(v-w.truth[t])**2));
   let discrepancy=0;
   for(const [j,xx,yy] of [[0,x,y],[1,p.offers.slice(8),w.replies.slice(8)]]){
      const X=p.X.concat(xx),Y=p.y.concat(yy);
      const soft=mse(D.cold(g,X,Y,w.query).soft),free=mse(independent(g,X,Y,w.query));
      discrepancy=Math.max(discrepancy,Math.abs(a.noAudit[j]-soft),Math.abs(a.alwaysFree[j]-free),Math.abs(a.audit[j]-(r.reject?free:soft)));
   }
   assert.ok(discrepancy<1e-9);
   checks.push({discrepancy,trueInvariant:preserved(env.functions[i]),reject:r.reject});
 }
 return {id:h.id,checks};
}
if(require.main===module){
 const src=A.read('valid_sources.jsonl');
 for(const file of process.argv.slice(2))for(const row of A.read(file))console.log(JSON.stringify(verify(src.find(h=>h.id===row.id),row)));
}
module.exports={verify};
