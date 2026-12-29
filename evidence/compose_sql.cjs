'use strict';
// Run with Node from evidence/ or call study(raw) on the recorded JSON.
// All predictors see only references and the answers to their own paid probes.
function study(raw,smoke=false) {
 const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)),sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length;
 function rng(seed){let x=seed;return ()=>{x=(1664525*x+1013904223)>>>0;return x/4294967296}}
 const error=(x,y)=>Math.log(x/y),check=x=>{if(!x)throw Error('invalid replay')};
 const library=raw.base.filter(p=>[1,2,3,6].includes(p.index));
 check(library.length===16);
 const average=(b,n)=>({...b,c:arr(112,i=>mean(b.work.slice(0,n).map(t=>t[i])))});
 const ref=library.map(p=>average(p,3));
 // Each graph says which of the two route models share their past.
 // 0 links everything. 1..4 break index identity, then optionally skew and dependence.
 // The generative prior of each graph sums to one.
 const match=(a,b,k)=>k===0?a===b:
   ((k===2||k===4||a.side===b.side)&&(k===3||k===4||a.dependent===b.dependent));
 function bank(base){
   const z=[];
   for(const a of base)for(const b of base){
     const c=arr(112,i=>(i%2?b:a).c[i]);
     z.push({left:base.indexOf(a),right:base.indexOf(b),c,mask:arr(5,k=>+match(a,b,k)),diff:arr(32,i=>c[48+2*i]-c[49+2*i])});
   }
   const norm=arr(5,k=>sum(z.map(h=>h.mask[k])));
   for(const h of z)h.p=h.mask.map((v,k)=>v/norm[k]);
   return z;
 }
 const dot=(a,b)=>sum(a.map((v,k)=>v*b[k]));
 const normalize=a=>{const t=sum(a);check(t>0);return a.map(q=>q/t)};
 // Robust log-cost observation noise and prior over graph structures.
 // Fit using predictive density on other databases. No target rows.
 function fit(n) {
   const scale=Math.max(.20,Math.min(.65,Math.sqrt(mean(library.flatMap(p=>p.work.slice(1,n).flatMap(t=>t.map((v,i)=>error(v,p.work[0][i])**2/2)))))));
   const evidence=[];
   for(const item of library){
     const z=bank(library.filter(p=>p.index!==item.index).map(p=>average(p,n)));
     for(const row of item.work.slice(0,n)){
       const ll=z.map(h=>-2.5*sum(row.slice(0,48).map((v,i)=>Math.log1p((error(v,h.c[i])/scale)**2/4))));
       const peak=Math.max(...ll);
       evidence.push(arr(5,k=>sum(ll.map((v,j)=>Math.exp(v-peak)*z[j].p[k]))));
     }
   }
   let prior=arr(5,()=>.2);
   for(let iter=0;iter<32;iter++){
     const r=evidence.map(q=>normalize(q.map((v,k)=>v*prior[k])));
     prior=normalize(arr(5,k=>1+sum(r.map(q=>q[k]))));
   }
   return {prior,scale,episodes:evidence.length};
 }
 const trained=fit(3),early=fit(2);
 const z=bank(ref);
 // Compare to structurally restricted priors under the very same likelihood.
 // Whole gets the same number of slots with zero mass on incompatible joins.
 const priors={learned:trained.prior,whole:[1,0,0,0,0],split:[0,1,0,0,0],independent:[0,0,0,0,1],
   flat:arr(5,()=>.2),early:early.prior};
 const start=Object.fromEntries(Object.entries(priors).map(([k,p])=>[k,normalize(z.map(h=>dot(h.p,p)))]));
 const update=(w,j,v)=>normalize(w.map((a,i)=>a*(1+(error(v,z[i].c[j])/trained.scale)**2/4)**-2.5));
 const predict=(w,id)=>sum(w.map((v,j)=>v*z[j].c[id]));
 function route(w,one=false){
   const j=one?w.indexOf(Math.max(...w)):-1;
   return arr(32,i=>+(one?z[j].diff[i]>0:sum(w.map((a,k)=>a*z[k].diff[i]))>0));
 }
 // A query is valuable only when switching between explanations could
 // change the cheaper route on the remaining workload. Approximate the
 // future reply by 12 noisy log-cost bins. Cache transfer to each bin.
 const bins=12;
 const bell=arr(48,j=>ref.map(h=>normalize(arr(bins,b=>(1+((Math.log(h.c[j])-.6*b)/trained.scale)**2/4)**-2.5))));
 function choose(w,taken,policy){
   let best=-Infinity,id=-1,net=0;
   const diff=arr(32,k=>sum(w.map((v,i)=>v*z[i].diff[k])));
   const before=sum(diff.map(Math.abs));
   const sums=arr(2,()=>arr(ref.length,()=>new Float64Array(32)));
   for(let i=0;i<w.length;i++){
     const h=z[i],a=sums[0][h.left],b=sums[1][h.right];
     for(let k=0;k<32;k++){const d=w[i]*h.diff[k];a[k]+=d;b[k]+=d}
   }
   for(let j=0;j<48;j++){
     if(taken.includes(j))continue;
     const price=predict(w,j);
     let s;
     if(policy==='variance'){
       const v=z.map(h=>Math.log(h.c[j])),m=dot(w,v);
       s=sum(v.map((x,i)=>w[i]*(x-m)**2));
     } else {
       const d=new Float64Array(32*bins);
       for(let i=0;i<ref.length;i++){
         const delta=sums[j%2][i];
         for(let b=0;b<bins;b++){
           const p=bell[j][i][b],offset=32*b;
           for(let k=0;k<32;k++)d[offset+k]+=p*delta[k];
         }
       }
       let after=0;
       for(const y of d)after+=Math.abs(y);
       s=(after-before)/2-price;
     }
     if(s>best){best=s;id=j;net=s}
   }
   return {id,net};
 }
 // A stop is binding for the adaptive arm. Longer prefixes are separately
 // charged forced-continuation diagnostics. Forced readers share purchases.
 function run(buy,policy,forced=null,seed=0){
   let w=start.learned,stop=4;
   const readers=Object.fromEntries(Object.entries(start)),r=rng(seed);
   const trace=[],path=[],taken=[];
   for(let t=0;t<=4;t++){
     const plans={};
     for(const [k,q] of Object.entries(readers))plans[k]=route(q);
     plans.single=route(w,true);
     path.push(plans);
     if(t===4)break;
     let action;
     if(forced)action={id:forced[t],net:0};
     else if(policy==='random'){
       let id;do{id=Math.floor(r()*48)}while(taken.includes(id));
       action={id,net:0};
     } else action=choose(w,taken,policy);
     if(action.net<=0&&stop===4&&policy==='value')stop=t;
     const {id}=action;
     check(id>=0&&id<48&&!taken.includes(id));
     const v=buy(id);taken.push(id);trace.push([id,v,action.net]);
     for(const k of Object.keys(readers))readers[k]=update(readers[k],id,v);
     w=readers.learned;
   }
   return {trace,path,stop,taken};
 }
 const blind=run(i=>predict(start.learned,i),'fixed').taken;
 const out=[],rr=rng(19373);
 for(const q of raw.targets){
   const index=Math.floor(q.profile/4);
   if(![0,4,5,7].includes(index))continue;
   const w=q.work,oracle=sum(arr(32,i=>Math.min(w[48+2*i],w[49+2*i])));
   const result={profile:q.profile,seed:q.seed,shift:q.shift,novel:index===0||index===7,oracle};
   const cost=routes=>sum(routes.map((r,k)=>w[48+2*k+r]))/oracle-1;
   const adapter=i=>{check(Number.isInteger(i)&&i>=0&&i<48);return w[i]};
   for(const mode of ['value','variance','random','blind']){
      const p=run(adapter,mode,mode==='blind'?blind:null,1+Math.floor(rr()*1e7));
      const excess=p.path.map(a=>cost(a.learned));
      const total=excess.map((v,n)=>v+sum(p.trace.slice(0,n).map(b=>b[1]))/oracle);
      result[mode]={excess,total,taken:p.taken};
      if(mode==='value'){
        result.stop=p.stop;result.trace=p.trace;
        result.fixed=Object.fromEntries(Object.keys(p.path[0]).map(k=>[k,p.path.map(a=>cost(a[k]))]));
        result.active=total[p.stop];
        const replay=run(adapter,'forced',p.taken);
        check(JSON.stringify(replay.path)===JSON.stringify(p.path));
      }
   }
   out.push(result);
   if(smoke&&out.length===2)break;
 }
 return {trained,early,blind,out};
}
if(typeof module!=='undefined'){
 module.exports={study};
 if(require.main===module)console.log(JSON.stringify(study(require('./sqlite_actual.json'))));
}
