'use strict';
const E=require('./motif_panel.cjs'),G=require('./motif_engine.cjs'),
 A=require('./internal_panel.cjs'),M=require('./motif.cjs'),I=require('./internal.cjs'),
 P=require('./prior.cjs');
function check(h,row){
 let count=0,max=0;
 function eq(x,y){if(JSON.stringify(x)!==JSON.stringify(y))throw Error('mismatch '+h.id)}
 function near(x,y){const d=Math.abs(x-y)/(1+Math.abs(y));if(!(d<1e-8))throw Error([h.id,x,y]);count++;max=Math.max(max,d)}
 const {base,p,engines}=E.setup(h),old=I.compile(base,p);
 eq(h.id,row.id);eq(base.tree,row.tree);
 for(const [k,r] of Object.entries(row.record)){
   const w=E.experiment(h.id,k).worlds[k==='stable'?k:row.site];
   const full=p.X.concat(p.offers),labels=p.y.concat(w.replies);
   eq(p.y,w.first);eq(r.arms.same.ids,r.arms.old.ids);
   eq(r.arms.grid.ids,[0,1,2,3,4,5,6,7]);
   const before=old.solve(j=>w.replies[j]);
   eq(before.edits,r.arms.old.edits);eq(before.trace.map(t=>t[0]),r.arms.old.ids);
   for(const [a,[curve,prior]] of Object.entries(E.specs())){
     const v=r.arms[a],e=engines.get(String(curve));
     if(v.ids.length!==8||new Set(v.ids).size!==8||v.ids.some(j=>j<0||j>=24))throw Error('purchase');
     if(a==='learn'){
       const z=e.solve(j=>w.replies[j],null,prior);
       eq(z.trace,r.trace);eq(z.edits,v.edits);
     }
     function score(edit,X,Y){
       const desc=e.L[edit];
       if(!desc)return P.avg(G.fresh(base,null,false,X,Y,w.query).map((x,j)=>(x-w.truth[j])**2));
       const paths=X.map(x=>M.encode(base,desc,x));
       const model=G.levels.map(t=>{
         const v=paths.map(p=>M.apply(p,t,curve)),m=P.avg(v),b=P.avg(Y);
         const d=v.reduce((s,z)=>s+(z-m)**2,.003);
         const a=v.reduce((s,z,i)=>s+(z-m)*(Y[i]-b),0)/d;
         const loss=v.reduce((s,z,i)=>s+(Y[i]-b-a*(z-m))**2,.003*a*a);
         return {loss,a,b,m,t};
       }).sort((a,b)=>a.loss-b.loss)[0];
       return P.avg(w.query.map((x,j)=>{
          const z=M.apply(M.encode(base,desc,x),model.t,curve);
          return (model.b+model.a*(z-model.m)-w.truth[j])**2;
       }));
     }
     for(const n of [1,2,8]){
       const ids=v.ids.slice(0,n);
       near(score(v.edits[n],p.X.concat(ids.map(j=>p.offers[j])),p.y.concat(ids.map(j=>w.replies[j]))),v.loss[n]);
     }
     near(score(v.edits[8],full,labels),v.cold);
   }
 }
 return {id:h.id,count,max};
}
if(require.main===module)for(const file of process.argv.slice(2)){
 const h=A.read(file.replace('motif_','history_')),v=A.read(file);
 if(h.length!==4||v.length!==4)throw Error('records');
 for(let j=0;j<4;j++)console.log(JSON.stringify(check(h[j],v[j])));
}
