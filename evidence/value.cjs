'use strict';
// Predict what each purchase will resolve. No simulator or grading inputs.
const {ar}=require('./temporal.cjs'),E=require('./motif_engine.cjs'),P=require('./prior.cjs');
function estimate(models,ids,y){
 const n=y.length,m=P.avg(y),dy=y.map(v=>v-m),ss=dy.reduce((s,x)=>s+x*x,0);
 const rows=[],mass=new Float64Array(models.length);let peak=-Infinity;
 for(let k=0;k<models.length;k++){
   const {graph,variants}=models[k],prior=Math.log((graph.site?.85/3:.15)/variants.length);
   for(const col of variants){
     let u=0,v=0,t=0;
     for(let i=0;i<n;i++){const x=col[ids[i]];u+=x;v+=x*x;t+=x*dy[i]}
     const d=.003+Math.max(0,v-u*u/n),a=t/d,b=m-a*u/n,e=Math.max(0,ss-a*t);
     const log=prior-.5*Math.log(d)-.5*(n+3)*Math.log(.016+e);
     rows.push({k,col,a,b,log,noise:Math.sqrt((.016+e)/(n+1))});
     peak=Math.max(peak,log);
   }
 }
 let z=0;
 for(const r of rows){z+=r.w=Math.exp(r.log-peak);mass[r.k]+=r.w}
 const j=mass.indexOf(Math.max(...mass));
 return {rows,z,peak:mass[j]/z,graph:models[j].graph};
}
const count=32;
function choices(models,p,ids,y){
 const {rows,z,peak}=estimate(models,ids,y),free=ar(24).filter(j=>!ids.includes(j+8));
 let at=0,total=0;
 const draws=ar(count,l=>{
   while(at<rows.length-1&&total+rows[at].w<(l+.5)*z/count)total+=rows[at++].w;
   const {k,col,a,b,noise}=rows[at];
   return {k,noise,v:ar(24,i=>a*col[i+8]+b)};
 });
 const winners=rows.slice().sort((a,b)=>b.w-a.w).slice(0,2);
 const n=ids.length-8,noise=P.avg(draws.map(r=>r.noise));
 const pairs=[];
 for(let l=0;l<count;l++)for(let h=0;h<l;h++){
    const a=draws[l],b=draws[h];
    let dist=0;
    for(let j=0;j<24;j++)dist+=(a.v[j]-b.v[j])**2;
    pairs.push({a,b,dist,tree:(a.k>>2)!==(b.k>>2),graph:a.k!==b.k});
 }
 return free.map(j=>{
   let mu=0,q=0;
   for(const r of rows){const x=r.a*r.col[j+8]+r.b;mu+=x*r.w;q+=x*x*r.w}
   mu/=z;const variance=Math.max(0,q/z-mu*mu);
   const col=draws.map(r=>r.v[j]-mu);
   let info=0,shape=0,wire=0,impact=0,relation=0;
   const overlap=new Float64Array(count).fill(1);
   let offset=0;
   for(let l=0;l<count;l++)for(let h=0;h<l;h++){
      const {a,b,dist,tree,graph}=pairs[offset++],dd=(col[l]-col[h])**2;
      const sim=Math.exp(-.25*dd/(a.noise**2+b.noise**2)),f=1-sim;
      overlap[l]+=sim;overlap[h]+=sim;
      info+=f;shape+=f*graph;wire+=f*tree;
      const cost=Math.max(0,(dist-dd)/23);
      impact+=f*cost;relation+=cost;
   }
   let reduction=0;const center=P.avg(col);
   for(let k=0;k<24;k++)if(k!==j){
     let cov=0;for(let l=0;l<count;l++)cov+=(col[l]-center)*draws[l].v[k];
     reduction+=cov*cov/(count*count*(variance+noise**2));
   }
   const entropy=P.avg(Array.from(overlap,v=>Math.log(count/v)));
   const x=p.offers[j],intensity=Math.abs(x[12]),range=ar(4,i=>Math.max(x[i],x[i+4],x[i+8])-Math.min(x[i],x[i+4],x[i+8]));
   const coverage=P.avg(range),spread=Math.sqrt(P.avg(range.map(v=>(v-coverage)**2)));
   const blind=[intensity,coverage,spread,Math.min(...range),Math.max(...range)];
   const f=[...blind,Math.log1p(variance/.003),Math.log1p(reduction/.01),entropy,
     info/pairs.length,shape/pairs.length,wire/pairs.length,impact/(relation+1e-9),
     Math.log1p(impact/pairs.length*100),Math.abs(mu),Math.sqrt(variance),P.avg(col.map(Math.abs))];
   const features=[...f,...f.map(v=>v*n/7),...f.map(v=>v*peak)];
   const predicted=winners.map(o=>o.a*o.col[8+j]+o.b);
   return {j,mu,predicted,variance,reduction,entropy,impact,features};
 });
}
function pick(rows,policy){
 const score=r=>typeof policy==='string'?(policy==='fixed'?-r.j:r[policy]):policy.reduce((s,w,i)=>s+r.features[i]*w,0);
 return rows.reduce((a,b)=>score(a)>=score(b)?a:b);
}
module.exports={estimate,choices,pick};
