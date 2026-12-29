'use strict';
// Exploratory, same underlying recipients and first four instrument calls.
// Reorder the six caller-addressable slots so that the four still unused
// have independent noise at positions 4..7. No other host changes.
const A=require('./internal_panel.cjs'),B=require('./group_belief.cjs'),H=require('./valid_host.cjs'),
 S=require('./group_stream.cjs'),R=require('./valid_density.cjs'),D=require('./orientation.cjs'),P=require('./prior.cjs'),
 assert=require('node:assert/strict');
const sig=g=>JSON.stringify([g.tree,g.site,g.rule]);
function batch(base,p,rules,trace){
 const z=rules.map(rule=>R.read({base,rule},p,trace.map(q=>q.x),trace.map(q=>q.y)));
 const peak=Math.max(...z.flatMap(q=>q.proper)),w=z.map(q=>q.proper.map(v=>Math.exp(v-peak)));
 const mass=w[0].map((v,k)=>v+w[1][k]),j=mass.indexOf(Math.max(...mass)),t=+(w[1][j]>w[0][j]);
 function mean(Q){
    const total=mass.reduce((a,b)=>a+b,0),out=Q.map(()=>0);
    for(let i=0;i<2;i++)for(const [k,m] of z[i].bank.entries()){
      const pred=D.predict(m.graph,z[i].fits[k].soft,Q);
      for(let l=0;l<Q.length;l++)out[l]+=pred[l]*w[i][k]/total;
    }
    return out;
 }
 return {g:z[t].bank[j].graph,mean,peak:mass[j]/mass.reduce((a,b)=>a+b,0),bank:z,w,j};
}
function trial(h,row){
 require('./hinge.cjs').install();assert.equal(h.id,row.id);
 const env=S.stream(h.id),{rules}=row,out=[];
 for(const [i,r] of row.logs.entries()){
   const path=r.trace.concat(r.third,{x:r.pair.x,y:r.fourth});
   const test=env.s.test.slice(),tail=test.slice(432,438),used=path.slice(2).map(q=>q.x[13]);
   test.splice(432,6,...used,...tail.filter(x=>!used.includes(x)));
   const {p,cases}=H.family(h.id,{...env.s,test,other:i===2?env.functions[2]:env.s.other});
   const which=i===0?0:1,w=cases[which],alt=cases[2+which],buy=w.instrument();
   for(const q of path)assert.equal(q.y,buy(q.x));
   const later=p.offers.slice(4).map((x,k)=>({x,y:buy(x)}));
   assert.deepEqual(later.map(q=>q.y),w.replies.slice(4));
   const more=later.slice(0,4),newset=path.concat(more),common=later.slice(4),full=path.concat(later);
   const swap=more.map(({x},k)=>({x,y:alt.replies[4+k]}));
   function online(steps){
     const b=B.build(h.base,p,rules);let g;
     for(const {x,y} of steps)g=b.next(x,y,true);
     return {g,b};
   }
   let {g:old,b}=online(path);
   assert.deepEqual([old.tree,old.site,rules.findIndex(v=>JSON.stringify(v)===JSON.stringify(old.rule))],r.graph);
   let g;for(const q of more)g=b.next(q.x,q.y,true);
   const eq=batch(h.base,p,rules,newset),laterEq=batch(h.base,p,rules,full);
   // Same tree and site. If the two switch functions tie exactly, do not
   // silently give a numerical tie to a different program.
   assert.deepEqual([g.tree,g.site],[eq.g.tree,eq.g.site]);
   const tie=Math.abs(eq.bank[0].proper[eq.j]-eq.bank[1].proper[eq.j])<1e-8;
   assert.ok(tie||sig(g)===sig(eq.g));
   const mse=u=>P.avg(u.map((v,j)=>(v-w.truth[j])**2));
   const loss=(v,d)=>mse(D.cold(v,p.X.concat(d.map(q=>q.x)),p.y.concat(d.map(q=>q.y)),w.query).soft);
   const grade=v=>[newset,common,full].map(d=>loss(v,d));
   const changeRule=(v,t)=>v.site&&t.site?{...v,rule:t.rule}:v;
   const cross=online(path.concat(swap)).g,replay=online(path.concat(path)).g;
   assert.equal(sig(online(newset).g),sig(g));
   const shape=q=>+(JSON.stringify(q.tree)===JSON.stringify(w.tree)&&q.site===w.site);
   const answer={veto:r.reject,revise:grade(g),locked:grade(old),cross:grade(cross),replay:grade(replay),
     ruleOnly:grade(changeRule(old,g)),shapeOnly:grade(changeRule(g,old)),restart:grade(eq.g),
     mean16:mse(eq.mean(w.query)),mean32:mse(laterEq.mean(w.query)),at32:loss(laterEq.g,full),
     shape:[shape(old),shape(g),shape(laterEq.g)],tie,changed:sig(g)!==sig(old),confidence:eq.peak,
     graph:[g.tree,g.site,rules.findIndex(q=>JSON.stringify(q)===JSON.stringify(g.rule))]};
   out.push(answer);
 }
 return {id:h.id,out};
}
module.exports={batch,trial};
if(require.main===module){
 const src=A.read('valid_sources.jsonl');
 for(const file of process.argv.slice(2))for(const row of A.read(file))console.log(JSON.stringify(trial(src.find(h=>h.id===row.id),row)));
}
