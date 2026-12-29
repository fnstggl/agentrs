'use strict';
// A learner update acts on a batch of proposed directions, of any length.
// The output chooses a scoring direction. Magnitude is removed at both levels.
const {ar}=require('./temporal.cjs'),P=require('./prior.cjs');
const dot=(x,y)=>x.reduce((s,v,j)=>s+v*y[j],0),avg=P.avg;
const norm=x=>Math.max(1e-12,Math.sqrt(dot(x,x)));
const unit=x=>{const n=norm(x);return x.map(v=>v/n)};
const combine=(a,w)=>ar(a[0].length,i=>a.reduce((s,x,j)=>s+x[i]*w[j],0));
function basis(raw){
 const g=raw.map(unit),n=g.length,d=g[0].length;
 const m=combine(g,g.map(()=>1/n)),dev=g.map(x=>x.map((v,i)=>v-m[i]));
 const avgAbs=ar(d,i=>avg(g.map(x=>Math.abs(x[i]))));
 const stat=ar(d,i=>Math.sqrt(avg(g.map(x=>x[i]**2))));
 const median=ar(d,i=>{const a=g.map(x=>x[i]).sort((a,b)=>a-b);return .5*(a[1]+a[2])});
 const cov=x=>combine(dev,dev.map(v=>dot(v,x)/n));
 if(n!==4)throw Error('four disjoint updates');
 const c=cov(m);
 return [m,m.map(Math.sign),median,m.map((v,i)=>v/(stat[i]+.02)),
         m.map((v,i)=>v*Math.abs(v)/(avgAbs[i]+.02)),c,cov(c),
         combine(g,g.map(x=>Math.max(0,dot(x,m))))].map(unit);
}
const start=[1,0,0,0,0,0,0,0];
function scales(all){
 const cnt=all.length*16*12,out=ar(19,()=>0);
 for(const h of all)for(const {samples} of h.rows)for(let j=0;j<19;j++){
   const m=avg(samples.map(a=>a[j]));
   for(const v of samples)out[j]+=(v[j]-m)**2;
 }
 return out.map(x=>Math.max(.01,Math.sqrt(x/cnt)));
}
function inputs(h,sd,cut=false){
 const stages=ar(3,()=>[]);
 for(const {t,samples} of h.rows){
   const x=samples.map(row=>sd.map((v,i)=>row[i]/v));
   const y=samples.map(row=>-Math.log(.004+row.at(-1)));
   if(cut)y.push(y.shift());
   const m=avg(y),u=y.map(v=>v-m);
   stages[t===0?0:t<3?1:2].push({x,u});
 }
 return stages.map(rows=>({rows,g:combine(rows.map(r=>combine(r.x,r.u)),rows.map(()=>1))}));
}
function derivative(theta,train,exam,detail=false){
 const grad=theta.map(()=>0);
 let value=0;
 for(let s=0;s<3;s++){
   const a=basis(train.map(h=>h[s].g)),v=combine(a,theta),w=unit(v);
   const rows=exam.flatMap(h=>h[s].rows);
   const back=w.map(()=>0);
   for(const {x,u} of rows){
     const logits=x.map(z=>dot(z,w)),max=Math.max(...logits);
     const e=logits.map(v=>Math.exp(v-max)),total=e.reduce((a,b)=>a+b,0);
     const q=e.map(z=>z/total),gain=dot(q,u);
     value+=gain/(3*rows.length);
     const dx=combine(x,q.map((z,i)=>z*(u[i]-gain)));
     for(let i=0;i<back.length;i++)back[i]+=dx[i]/(3*rows.length);
   }
   const proj=dot(w,back),len=norm(v),dv=back.map((z,i)=>(z-w[i]*proj)/len);
   for(let i=0;i<grad.length;i++)grad[i]+=dot(a[i],dv);
 }
 return detail?{value,grad}:grad;
}
function pupil(theta,pack,sd,cut=false){
 const hist=pack.map(h=>inputs(h,sd,cut));
 return ar(3,s=>unit(combine(basis(hist.map(h=>h[s].g)),theta)).map((x,i)=>x/sd[i]));
}
function train(data,seed){
 const rng=P.rng(seed),groups=[];
 for(let t=0;t<32;t++){
   const ids=ar(data.length);
   for(let i=ids.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]]}
   groups.push(ar(4,k=>ids.slice(8*k,8*k+8).map(i=>data[i])));
 }
 function teach(theta,teacher,t){
   const proposals=groups[t].map(block=>derivative(theta,block.slice(0,4),block.slice(4)));
   const update=unit(combine(basis(proposals),teacher));
   return unit(theta.map((v,i)=>v+.085*update[i]));
 }
 let founder=start;
 for(let t=0;t<8;t++)founder=teach(founder,start,t);
 let live=founder,fixed=founder,simple=founder;
 const records=[];
 for(let gen=1;gen<=3;gen++){
   const parent=live;
   for(let t=8*gen;t<8*gen+8;t++){
      live=teach(live,parent,t);fixed=teach(fixed,founder,t);simple=teach(simple,start,t);
   }
   if(gen===1&&JSON.stringify(live)!==JSON.stringify(fixed))throw Error('first generation differs');
   records.push({gen,live,fixed,simple});
 }
 return {seed,founder,records};
}
module.exports={scales,inputs,pupil,train,derivative,start};
