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
 if(!Q)return peak+Math.log(sum);
 return Q.map(x=>all.reduce((v,o)=>v+Math.exp(o.m-peak)*(o.s*o.call(x)+o.b),0)/sum);
}

const RH=require('./rewire.cjs'),SH=require('./switch_host.cjs'),SS=require('./switch_source.cjs'),
 L=require('./retain.cjs');
function verify(h,r){
 assert.equal(h.id,r.id);
 const {p,key,cases}=SH.family(h.id),s=SS.source(h,key,p);
 const t=RH.mutate(s.tree),[curve,weights]=B.specs().learn;
 let maxLog=0,maxLoss=0,ranked=0,fits=0;
 for(const [k,w] of cases.entries()){
   const x=p.X.concat(p.offers.slice(0,16)),y=p.y.concat(w.replies.slice(0,16)),v=r.results[k];
   const ranking=t.map((tree,id)=>{
      const lang=E.language(tree);
      const top=weights.map((prior,j)=>({edit:lang[j]&&{...lang[j],curve},j,prior})).sort((a,b)=>b.prior-a.prior||a.j-b.j).slice(0,13);
      assert(top.some(e=>!e.j));
      const q=Object.values(s.models).map(op=>direct({base:{tree,ops:[s.smooth,op]},entries:top},x,y,null));
      return [id,Math.log(Math.exp(q[0])+Math.exp(q[1]))];
   }).sort((a,b)=>b[1]-a[1]);
   ranked+=t.length;
   for(let j=0;j<2;j++){
      assert.equal(v.lead[j][0],ranking[j][0]);
      maxLog=Math.max(maxLog,Math.abs(v.lead[j][1]-ranking[j][1]));
   }
   const tree=t[ranking[0][0]];
   const frozen=Object.values(s.models).map(op=>{
     const base={tree,ops:[s.smooth,op]},engine=E.compile(base,p,curve);
     const z=engine.infer(T.ar(24),y,weights);
     return L.compile(base,engine.L,weights)(L.roster(z.posterior,z.best));
   });
   for(const n of [24,32]){
      const a=frozen.map(m=>direct(m,p.X.concat(p.offers).slice(0,n),p.y.concat(w.replies).slice(0,n),w.query));
      const err=P.avg(w.truth.map((y,i)=>(y-.5*(a[0][i]+a[1][i]))**2));
      maxLoss=Math.max(maxLoss,Math.abs(v.losses[n].joint-err));fits++;
   }
 }
 assert(maxLog<1e-7&&maxLoss<1e-8);
 return {id:h.id,maxLog,maxLoss,ranked,fits};
}
for(const f of process.argv.slice(2)){
 const block=Number(f.split('_').at(-1).split('.')[0]),pos=block%3===0?0:3;
 console.log(JSON.stringify(verify(A.read(f.replace('joint_','jointbase_'))[pos],A.read(f)[pos])));
}
