'use strict';
// A competing hypothesis: the unknown response orientation is independent
// at each setting. Integrate over ALL 2^m local orientations, keeping the
// same sites, calibration prior, gain grid, and original input rows.
const G=require('./polarity_graph.cjs');
function decide(models,trace,p){
 const y=p.y.concat(trace.map(q=>q[5])),n=y.length;
 if(n>16||n<=8)throw Error('purchase count');
 const width=1<<(n-8);
 const mean=y.reduce((s,v)=>s+v,0)/n;
 let ss=0;for(const t of y)ss+=(t-mean)**2;
 function log(a,b,c){
    const d=.003+Math.max(0,b-a*a/n);
    return -.5*Math.log(d)-.5*(n+3)*Math.log(.016+Math.max(0,ss-c*c/d));
 }
 const live=[],unknown=[];
 for(let i=0;i<models.length;i++){
   const {graph,variants}=models[i];
   const constant=Math.log((graph.site?.85/3:.15)/variants.length);
   let sum=0,sq=0,xy=0;
   for(let j=0;j<8;j++){
     const v=variants[0][j];sum+=v;sq+=v*v;xy+=v*(y[j]-mean);
   }
   let real=-Infinity,random=-Infinity;
   const add=(a,b)=>a>b?a+Math.log1p(Math.exp(b-a)):b+Math.log1p(Math.exp(a-b));
   for(let k=0;k<Math.ceil(variants.length/2);k++){
     const m=variants.length-1-k;
     const S=new Float64Array(width),T=S.slice(),C=S.slice(); S[0]=sum;T[0]=sq;C[0]=xy;
     for(let r=0;r<n-8;r++){
       const j=8+trace[r][0],a=variants[k][j],b=variants[m][j],u=y[8+r]-mean;
       for(let l=0;l<(1<<r);l++){
         const t=l+(1<<r);
         S[t]=S[l]+b;T[t]=T[l]+b*b;C[t]=C[l]+b*u;
         S[l]+=a;T[l]+=a*a;C[l]+=a*u;
       }
     }
     let peak=-Infinity,all=0;
     for(let t=0;t<width;t++){
       const z=log(S[t],T[t],C[t]);
       if(z>peak){all*=Math.exp(peak-z);peak=z}
       all+=Math.exp(z-peak);
       if(t===0||t===width-1&&m!==k)real=add(real,z);
     }
     random=add(random,peak+Math.log(all*(m===k?1:2)/width));
   }
   live.push(real+constant);unknown.push(random+constant);
 }
 function total(a){const m=Math.max(...a);return m+Math.log(a.reduce((s,v)=>s+Math.exp(v-m),0))}
 const odds=total(live)-total(unknown);
 const best=a=>models[a.indexOf(Math.max(...a))].graph;
 const blind={...best(unknown),rule:[],independent:true};
 return {odds,reference:Math.max(...(odds>0?live:unknown)),blind,chosen:odds>0?best(live):blind};
}
// Cold fit in the absence of a reliable rule. The expectation of a
// nonlinear downstream gate is the mean of its two signed evaluations.
// Weight less certain observations by their conditional variance.
function fit(g,X,y,Q){
 if(!g.independent)return G.fit(g,X,y,Q);
 const r={...g,rule:[[0,1]]};
 let best;
 for(const t of g.site?[.15,.3,.45,.65,.9]:[0]){
   let s=0,v=0,b=0,p=.003,c=0;
   const rows=X.map((x,i)=>{
     const a=G.run(r,x,t),d=G.run(r,x,-t),u=(a+d)/2,h=.0064+((a-d)/2)**2,w=.0064/h;
     s+=w;v+=w*u;b+=w*y[i];p+=w*u*u;c+=w*u*y[i];
     return [u,h,y[i]];
   });
   const slope=(c-v*b/s)/(p-v*v/s),offset=(b-slope*v)/s;
   const err=rows.reduce((z,[u,h,l])=>z+Math.log(h)+(slope*u+offset-l)**2/h,0);
   if(!best||err<best.err)best={slope,offset,err,t};
 }
 return Q.map(x=>best.offset+best.slope*(G.run(r,x,best.t)+G.run(r,x,-best.t))/2);
}
module.exports={decide,fit};
