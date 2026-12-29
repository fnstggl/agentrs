'use strict';
// Posthoc controls. Larger conventional projection, and thresholded
// sparse power iteration with the same number of seeds and updates.
const A=require('./internal_panel.cjs'),H=require('./polarity_host.cjs'),B=require('./polarity_device.cjs'),
 S=require('./switch_source.cjs'),G=require('./polarity_graph.cjs'),U=require('./polarity_trust.cjs'),
 W=require('./polarity.cjs'),P=require('./prior.cjs'),E=require('./motif_engine.cjs'),{ar}=require('./temporal.cjs'),
 assert=require('node:assert/strict');
function controls(data){
 const rows=data.map(row=>row.map(([x,y])=>[x,Math.tanh(y)]));
 const view=new Float64Array(4096),pairs=[];
 for(const row of rows)for(const [i,[x,y]] of row.entries())for(const [u,v] of row.slice(0,i))if(u!==x){
   view[x^u]+=y*v;pairs.push([x,u,y*v]);
 }
 W.walsh(view);
 function top(v,n){
   return ar(4096).sort((i,j)=>v[j]-v[i]||i-j).slice(0,n);
 }
 const keys=top(view,64);
 function spectral(n){
   const basis=keys.slice(0,n);
   const V=rows.map(r=>basis.map(m=>r.reduce((s,[x,y])=>s+W.bit(m&x)*y,0)));
   let v=basis.map((m,i)=>+(i===0));
   for(let t=0;t<48;t++){
     const next=v.map(()=>0);
     for(const a of V){
       const z=a.reduce((s,p,j)=>s+p*v[j],0);
       for(let j=0;j<n;j++)next[j]+=z*a[j];
     }
     const scale=Math.hypot(...next)||1;
     v=next.map(x=>x/scale);
   }
   return basis.map((m,j)=>[m,v[j]]);
 }
 let best,bestScore=-Infinity;
 for(const seed of keys.slice(0,8)){
   let vec=[[seed,1]];
   for(let i=0;i<4;i++){
     const z=new Float64Array(4096),p=z.slice();
     for(const [m,y] of vec)p[m]=y;
     W.walsh(p);
     for(const [x,u,w] of pairs){z[x]+=w*p[u];z[u]+=w*p[x]}
     W.walsh(z);
     const support=top(Float64Array.from(z,Math.abs),32);
     const norm=Math.hypot(...support.map(j=>z[j]))||1;
     vec=support.map(m=>[m,z[m]/norm]);
     const value=pairs.reduce((s,[x,u,w])=>s+W.run(vec,x)*W.run(vec,u)*w,0);
     if(value>bestScore){bestScore=value;best=vec}
   }
 }
 return {pca16:spectral(16),pca32:spectral(32),pca64:spectral(64),sparse:best};
}
function examine(h,r){
 const start=Date.now(),ctx=H.stream(h.id),rules=controls(ctx.practice);
 const {p,cases,key}=B.family(h.id,ctx),s=S.source(h,key,p),w=cases[0],X=p.X.concat(p.offers),y=p.y.concat(w.replies);
 function loss(z){return P.avg(z.map((a,j)=>(a-w.truth[j])**2))}
 const out={id:h.id};
 for(const [k,g] of Object.entries(rules)){
    const models=G.compile(s,g),q=G.investigate(models,p,j=>w.replies[j]);
    const graph=U.decide(models,q.trace,p).chosen,ix=q.at;
    const at=n=>loss(U.fit(graph,n===32?X:ix.map(j=>X[j]),n===32?y:ix.map(j=>y[j]),w.query));
    out[k]=[at(16),at(32),.5+Math.abs(P.avg(ctx.test.map(x=>W.run(g,x)*ctx.hidden(x))))/2];
 }
 assert.ok(Math.abs(out.pca16[1]-r.arms.spectralSelect[32])<1e-9);
 // Give the correct wiring and site to a diagnostic only. Measure how
 // much of the remaining error is continuous amplitude quantization.
 function grid(tree,site,op,levels){
    const graph={tree,site,ops:[s.smooth,op],rule:r.rule};
    const choices=levels.map(t=>({t,...E.affine(X.map(x=>G.run(graph,x,t)),y)}));
    const f=choices.sort((a,b)=>a.err-b.err)[0];
    return loss(w.query.map(x=>f.a*G.run(graph,x,f.t)+f.b));
 }
 const fine=ar(181,i=>(i-90)/100);
 out.oracleWire=grid(w.tree,w.site,s.models.full,E.levels);
 out.oracleFine=grid(w.tree,w.site,s.models.full,fine);
 out.originalFine=grid(w.tree,w.site,s.models.original,fine);
 out.liveFine=grid(...r.live,s.models.full,fine);
 out.ms=Date.now()-start;
 return out;
}
if(require.main===module)for(const j of process.argv.slice(2)){
 const x=A.read('polarity_'+j+'.jsonl');
 for(const [i,h] of A.read('contextbase_'+j+'.jsonl').entries())console.log(JSON.stringify(examine(h,x[i])));
}
module.exports={controls};
