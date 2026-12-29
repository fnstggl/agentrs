'use strict';
// Recompute evidence by explicit enumeration, sign settings by string
// parity, and refits from the 2x2 normal equations. Reuse simulator,
// switch model and wiring grammar. No call to the investigator or judge.
const A=require('./internal_panel.cjs'),H=require('./polarity_host.cjs'),B=require('./polarity_device.cjs'),
 S=require('./switch_source.cjs'),D=require('./moment_trial.cjs'),R=require('./rewire.cjs'),
 E=require('./motif_engine.cjs'),assert=require('node:assert/strict');
function check(h,record){
 const ctx=H.stream(h.id),{p,cases,key}=B.family(h.id,ctx),s=S.source(h,key,p);
 const X=p.X.concat(p.offers),target=cases[0],Y=p.y.concat(target.replies);
 const fit=record.trace.map(q=>q[0]+8),ids=[0,1,2,3,4,5,6,7,...fit];
 assert.equal(new Set(ids).size,16);
 for(let i=0;i<8;i++)assert.equal(Y[fit[i]],record.trace[i][5]);
 const signs=x=>record.rule.reduce((z,[m,w])=>z+w*(-1)**((m&x).toString(2).split('1').length-1),0)<0?-1:1;
 const acc=.5+Math.abs(ctx.test.reduce((z,x)=>z+signs(x)*ctx.hidden(x),0))/2048;
 assert.equal(acc,record.acc.full);
 function value(t,site,x,a,j=1){
    if(Number.isInteger(t))return x[t];
    const u=value(t[1],site,x,a,j*2),v=value(t[2],site,x,a,2*j+1);
    return D.evalNode(t[0]?s.models.full:s.smooth,u,v)+(j===site?a*x[12]:0);
 }
 function solve(z,y){
   let u=0,v=0,w=.003,b=0;const n=y.length;
   for(let i=0;i<n;i++){u+=z[i];v+=y[i];w+=z[i]*z[i];b+=z[i]*y[i]}
   const d=w-u*u/n,a=(n*b-u*v)/(n*w-u*u),c=(w*v-u*b)/(n*w-u*u);
   const err=y.reduce((s,q,j)=>s+(q-a*z[j]-c)**2,.003*a*a);
   return {log:-.5*(Math.log(d)+(n+3)*Math.log(.016+err)),a,c,err};
 }
 const sum=a=>a.reduce((s,x)=>s+x,0);
 let active=0,blind=0,peak=-Infinity,choice;
 const y=ids.map(i=>Y[i]);
 for(const t of R.mutate(s.tree)){
   function possible(t,i=1){return typeof t==='number'?[]:[i,...possible(t[1],i*2),...possible(t[2],2*i+1)]}
   for(const site of [0,...possible(t)]){
     let P=0,Q=0;
     for(const theta of site?[.15,.30,.45,.65,.9]:[0]){
       const mass=site?.85/15:.15;
       const plus=ids.map(j=>value(t,site,X[j],theta*signs(X[j][13])));
       const minus=ids.map(j=>value(t,site,X[j],-theta*signs(X[j][13])));
       for(let mask=0;mask<256;mask++){
         const z=plus.map((f,i)=>i>=8&&((mask>>(i-8))&1)?minus[i]:f);
         const l=mass*Math.exp(solve(z,y).log);
         Q+=l/256;if(mask===0||mask===255)P+=l/2;
       }
     }
     active+=P;blind+=Q;
     if(P>peak){peak=P;choice=[t,site]}
   }
 }
 assert.deepEqual(choice,record.live);
 const delta=Math.abs(Math.log(active/blind)-record.ownOdds);
 assert.ok(delta<1e-6);
 const [tree,site]=choice;
 const errors=[ids,Array.from(X.keys())].map(ix=>{
    const trained=(site?E.levels:[0]).map(t=>({t,...solve(ix.map(i=>value(tree,site,X[i],t*signs(X[i][13]))),ix.map(i=>Y[i]))})).sort((a,b)=>a.err-b.err)[0];
    const mse=sum(target.query.map((x,i)=>(trained.a*value(tree,site,x,trained.t*signs(x[13]))+trained.c-target.truth[i])**2))/target.truth.length;
    return Math.abs(mse-record.arms.active[ix.length]);
 });
 assert.ok(Math.max(...errors)<1e-9);return {id:h.id,delta,errors};
}
for(const j of process.argv.slice(2)){
 const h=A.read('contextbase_'+j+'.jsonl'),x=A.read('polarity_'+j+'.jsonl');
 const i=Number(j)%4;
 console.log(JSON.stringify(check(h[i],x[i])));
}
