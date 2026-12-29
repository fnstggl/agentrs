'use strict';
// Can one surprising output overturn the retained computation?
const R=require('./reconsider.cjs'),U=require('./transit.cjs'),T=require('./temporal.cjs'),
  S=require('./suspect.cjs'),P=require('./prior.cjs'),I=require('./internal.cjs');
const {ar}=T,G=U.graph.length,N=81*G;
const lag=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));
function predict(ops,p,prior){
 const u=P.avg(p.y),n=p.y.length,center=p.y.map(y=>y-u),v=center.reduce((s,y)=>s+y*y,0);
 const robust=new Float64Array(N),point=robust.slice(),a=point.slice(),b=a.slice(),values=new Float64Array(n);
 for(let h=0;h<81;h++){
   const inputs=p.X.map(x=>lag[h].map((t,j)=>x[4*t+j]));
   for(let g=0;g<G;g++){
     const j=h*G+g;
     let s=0,q=0,c=0;
     for(let t=0;t<n;t++){
       const z=values[t]=S.value(U.graph[g],ops,inputs[t]);s+=z;q+=z*z;c+=z*center[t];
     }
     const m=s/n,d=.003+Math.max(0,q-s*m),rss=Math.max(0,v-c*c/d);
     a[j]=c/d;b[j]=u-a[j]*m;
     // Include the model in which every observation is faithful, as well
     // as each model in which a single branch assignment may be wrong.
     const raw=point[j]=prior[j]/Math.sqrt(d)*Math.pow(.016+rss,-.5*(n+3));
     let total=0;
     for(let t=0;t<n;t++){
       const x=values[t]-m,r=center[t]-a[j]*x,z=1-1/n-x*x/d;
       const drop=Math.max(0,rss-r*r/z);
       const den=d*z*n/(n-1);
       total+=Math.pow(.016+drop,-.5*(n+2))/Math.sqrt(den);
     }
     robust[j]=raw+.004*prior[j]*total;
   }
 }
 return {point,robust,a,b};
}
function winner(w){let j=0;for(let i=1;i<w.length;i++)if(w[i]>w[j])j=i;return j}
function design(ops,f,seed){
 const w=f.robust,sum=w.reduce((s,x)=>s+x,0),best=winner(w),peak=w[best]/sum;
 let j=0,c=0;
 const sample=ar(64,i=>{
   while(j+1<N&&c+w[j]<(i+.5)*sum/64)c+=w[j++];
   return j;
 });
 if(!sample.includes(best))sample[0]=best;
 const r=P.rng(seed),ids=Array.from(new Set(sample)),programs=ids.map(j=>R.tree(j));
 const wf=ids.map(j=>sample.filter(x=>x===j).length/64);
 let total=0,top=-1,choice,random,forecasts;
 for(let t=0;t<128;t++){
   const x=ar(12,()=>2*r()-1).concat(0,0);
   if(!t)random=x;
   const mu=ids.map((j,i)=>f.a[j]*S.value(programs[i],ops,x)+f.b[j]);
   const mean=mu.reduce((s,v,i)=>s+wf[i]*v,0);
   const score=mu.reduce((s,v,i)=>s+wf[i]*Math.min(1,(v-mean)**2),0);
   total+=score;
   if(score>top){
     top=score;choice=x;forecasts=mu.map((v,i)=>[ids[i],wf[i],v]).sort((a,b)=>b[1]-a[1]).slice(0,3);
   }
 }
 return {best,peak,ask:total/128>.0025,risk:total/128,choice,random,forecasts};
}
function investigate(base,p,weights,buy,random=false,init=null){
 const X=p.X.slice(),y=p.y.slice(),trace=[];
 let f=init||predict(base.ops,{X,y},weights);
 for(let i=0;i<2;i++){
   const z=design(base.ops,f,761731+137*i);
   if(!z.ask)break;
   const x=random?z.random:z.choice;
   const before=z.forecasts.map(([j,w])=>[j,w,f.a[j]*S.value(R.tree(j),base.ops,x)+f.b[j]]);
   const reply=buy(x);
   trace.push({x,before,reply,risk:z.risk});
   X.push(x);y.push(reply);
   f=predict(base.ops,{X,y},weights);
 }
 return {tree:R.tree(winner(f.robust)),trace};
}
// Reserve generated zero-control experiments out of the same eight. No
// additional target replies are solicited by this stage.
function play(base,p,trace,buy){
 const tests=trace.map(t=>t.x);
 const engine=I.compile(base,{...p,offers:p.offers.concat(tests)});
 const ids=ar(8),y=p.y.slice(),free=ar(24),paid=[],edits=[];
 let f;
 for(let k=0;k<=8;k++){
   f=engine.infer(ids,y);edits.push(f.best);
   if(k===8)break;
   if(k<trace.length){ids.push(32+k);y.push(trace[k].reply);continue}
   const t=T.pick(T.rank(f,free),'info');
   const answer=buy(t.id);
   paid.push(t.id);ids.push(8+t.id);y.push(answer);free.splice(free.indexOf(t.id),1);
 }
 return {paid,edits};
}
module.exports={predict,winner,design,investigate,play};
