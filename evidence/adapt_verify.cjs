'use strict';
// A second implementation. Fit each subset by weighted centering with
// no rank updates, then integrate all coefficients before grading.
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),S=require('./span_panel.cjs'),
 P=require('./prior.cjs'),K=require('./span_host.cjs'),V=require('./hinge_panel.cjs'),
 J=require('./judge_panel.cjs'),H=require('./judge_host.cjs'),T=require('./temporal.cjs'),
 C=require('./exceptions.cjs'),E=require('./motif_engine.cjs'),assert=require('node:assert/strict');
function direct(model,X,Y,Q){
 const n=Y.length,all=[];let peak=-Infinity;
 for(const {j,edit,prior} of model.entries){
   const levels=j?E.levels:[0];
   for(const a of levels){
     const call=x=>E.run(model.base,edit,a,x),z=X.map(call);
     let w=0,s=0,b=0,m=-Infinity;
     for(let i=-1;i<n;i++)for(let k=-1;k<Math.max(0,i);k++){
       const count=+(i>=0)+ +(k>=0),d=n-.99*count;
       let sx=0,sy=0;
       for(let r=0;r<n;r++){
         const v=r===i||r===k?.01:1;sx+=v*z[r];sy+=v*Y[r];
       }
       sx/=d;sy/=d;
       let aa=.003,ab=0;
       for(let r=0;r<n;r++){
         const v=r===i||r===k?.01:1;aa+=v*(z[r]-sx)**2;ab+=v*(z[r]-sx)*(Y[r]-sy);
       }
       const slope=ab/aa,offset=sy-slope*sx;
       let err=.003*slope*slope;
       for(let r=0;r<n;r++)err+=(r===i||r===k?.01:1)*(Y[r]-offset-slope*z[r])**2;
       const p=[.5,.35/n,.30/n/(n-1)][count]*prior/levels.length;
       const ll=Math.log(p)-.5*Math.log(aa*d/n*100**count)-.5*(n+3)*Math.log(.016+err);
       if(ll>m){
         const f=Math.exp(m-ll);w*=f;s*=f;b*=f;m=ll;
       }
       const v=Math.exp(ll-m);w+=v;s+=v*slope;b+=v*offset;
     }
     all.push({m,w,s,b,call});peak=Math.max(peak,m);
   }
 }
 const sum=all.reduce((v,o)=>v+o.w*Math.exp(o.m-peak),0);
 return Q.map(x=>all.reduce((v,o)=>v+Math.exp(o.m-peak)*(o.s*o.call(x)+o.b),0)/sum);
}
function verify(h,r){
 assert.equal(h.id,r.id);let max=0,checks=0;
 for(const key of ['corner','smooth']){
    const s=S.source(h,key),d=J.design(s,P.rng(80701+h.id*17),H.meter(h.id,key),'active');
    assert.equal(d.choices.agent,r.data[key].commit);
    for(const [arm,name] of ['original','full',d.choices.agent].entries()){
       const p=arm===2?d.p:s.p,eng=V.build({...s,p},name);
       for(const k of J.kinds){
          const w=(key==='smooth'?K:B).experiment(h.id,k,S.seed).worlds[k==='stable'?k:r.site];
          const y=arm===2?d.y.concat(w.replies.slice(0,22)):w.replies;
          const st=V.execute(eng,p,i=>y[i],T.ar(8)).stages.at(-1);
          assert.deepEqual([st.best,st.list],r.data[key].record[k].roster[arm]);
          const model=eng.pack(st.list);
          for(const n of [8,24]){
             const X=p.X.concat(p.offers.slice(0,n)),Y=p.y.concat(y.slice(0,n));
             const a=C.refit(model,X,Y,w.query),b=direct(model,X,Y,w.query);
             for(let j=0;j<b.length;j++){max=Math.max(max,Math.abs(a.z[j]-b[j])/(1+Math.abs(b[j])));checks++}
             if(arm===2){
               const loss=P.avg(b.map((v,j)=>(v-w.truth[j])**2));
               assert(Math.abs(loss-r.data[key].record[k].loss[n===8?'early':'late'].active_robust)<1e-9);
             }
          }
       }
    }
 }
 assert(max<1e-8);return {id:h.id,max,checks};
}
for(const f of process.argv.slice(2))console.log(JSON.stringify(verify(A.read(f.replace('adapt_','adaptbase_'))[0],A.read(f)[0])));
