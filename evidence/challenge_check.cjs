'use strict';
const Z=require('./challenge_panel.cjs'),I=require('./internal.cjs'),Q=require('./internal_check.cjs'),
 C=require('./challenge.cjs'),A=require('./internal_panel.cjs'),D=require('./reconsider_panel.cjs'),
 R=require('./reconsider.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs');
function check(h,out){
 let count=0,max=0;
 const equal=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error('mismatch '+h.id)};
 const near=(x,y)=>{const d=Math.abs(x-y)/(1+Math.abs(y));if(!(d<1e-7))throw Error('error '+[h.id,x,y]);max=Math.max(d,max);count++};
 equal(h.id,out.id);
 const {base,old,memory}=D.source(h),w=R.diffuse(R.prior(base.ops,old,memory));
 const leaves=t=>typeof t==='number'?[t]:leaves(t[1]).concat(leaves(t[2]));
 const ref=Z.trials(h.id,false);
 const all=e=>e.p.X.concat(e.p.offers,e.worlds.deep.query);
 const refX=all(ref),refIdx=leaves(ref.hidden);
 for(const k of ['steady','changed']){
   const env=Z.trials(h.id,k==='changed'),{p,hidden,worlds}=env;
   const idx=leaves(hidden);
   equal(hidden,out[k].hidden);equal(idx.filter((x,i)=>x!==refIdx[i]).length,+(k==='changed'));
   all(env).forEach((x,i)=>equal(idx.map(j=>x[j]),refIdx.map(j=>refX[i][j])));
   const jobs=out[k].record,first=C.predict(base.ops,p,w);
   equal(jobs.plain.tree,R.tree(C.winner(first.point)));
   equal(jobs.robust.tree,R.tree(C.winner(first.robust)));
   // Independent direct deletion refits instead of the rank-one formula.
   const chosen=[C.winner(first.point),C.winner(first.robust),C.winner(w),h.id%77760];
   for(const j of chosen){
     const t=R.tree(j),z=p.X.map(x=>Q.compose(t,base.ops,null,0,x,false));
     function support(skip){
       const x=z.filter((_,i)=>i!==skip),y=p.y.filter((_,i)=>i!==skip),m=P.avg(x),b=P.avg(y);
       const d=x.reduce((s,v)=>s+(v-m)**2,.003);
       const a=x.reduce((s,v,i)=>s+(v-m)*(y[i]-b),0)/d;
       const e=x.reduce((s,v,i)=>s+(y[i]-b-a*(v-m))**2,.003*a*a);
       return w[j]/Math.sqrt(d)*Math.pow(.016+e,-.5*(y.length+3));
     }
     near(first.point[j],support(-1));near(first.robust[j],support(-1)+.004*T.ar(8,support).reduce((s,v)=>s+v,0));
   }
   for(const a of ['active','random']){
     const b=C.investigate(base,p,w,env.meter(),a==='random',first);
     equal(b.trace,jobs[a].trace);equal(b.tree,jobs[a].tree);
   }
   for(const [a,arm] of Object.entries(jobs)){
      const b={tree:arm.tree,ops:base.ops},L=I.language(b.tree);
      for(const [name,r] of Object.entries(arm.cases)){
        const u=worlds[name];
        if(r.paid.length+arm.trace.length!==8||r.paid.some(j=>j<0||j>=24)||new Set(r.paid).size!==r.paid.length)throw Error('budget');
        const X=p.X.concat(arm.trace.map(t=>t.x),r.paid.map(j=>p.offers[j]));
        const y=p.y.concat(arm.trace.map(t=>t.reply),r.paid.map(j=>u.replies[j]));
        near(Q.score(b,L[r.edit],false,X,y,u),r.loss.at(-1));
        near(Q.score(b,L[r.edit],false,p.X.concat(p.offers),p.y.concat(u.replies),u),r.cold);
      }
   }
 }
 return {id:h.id,count,max};
}
if(require.main===module)for(const file of process.argv.slice(2)){
 const H=A.read(file.replace('challenge_','history_')),z=A.read(file);
 if(H.length!==4||z.length!==4)throw Error('length');
 for(let i=0;i<4;i++)console.log(JSON.stringify(check(H[i],z[i])));
}
