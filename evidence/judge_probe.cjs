'use strict';
// Only estimated source programs and paid observations enter the designer.
const E=require('./motif_engine.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function propose(s,rand,passive=false){
 const points=ar(512,()=>ar(12,()=>2*rand()-1).concat(0,0));
 const score=name=>{
   const b={tree:s.tree,ops:[s.smooth,s.models[name]]};
   const a=x=>E.run(b,null,0,x),f=E.affine(s.p.X.map(a),s.p.y);
   return {err:f.err,z:points.map(x=>f.b+f.a*a(x))};
 };
 const o=score('original'),f=score('full');
 const d=points.map((_,i)=>f.z[i]-o.z[i]);
 const order=ar(points.length).sort((a,b)=>Math.abs(d[b])-Math.abs(d[a]));
 // A representative large disagreement, with a second probe at a
 // different setting. No target question inputs used.
 const pool=order.filter(i=>Math.abs(d[i])>=.25*Math.abs(d[order[0]]));
 const j=passive?0:pool[Math.floor(pool.length/4)];
 const avg2=P.avg(d.map(z=>z*z));
 const merit=i=>Math.abs(d[i])*Math.sqrt(P.avg(points[i].map((z,l)=>(z-points[j][l])**2)));
 const k=passive?1:order.filter(i=>i!==j).slice(0,16).reduce((a,b)=>merit(a)>merit(b)?a:b);
 return {asks:[j,k].map(i=>({x:points[i],old:o.z[i],revised:f.z[i]})),
   base:[1,Math.tanh(Math.log((o.err+.008)/(f.err+.008))),Math.min(1,Math.sqrt(avg2)*6),pool.length/512,
     Math.min(1,Math.abs(d[order[0]])),(s.models.full.segments?.length||2)/10]};
}
function features(proposal,y){
 const {asks,base}=proposal;
 const support=asks.map(({old:a,revised:b},i)=>Math.tanh(((y[i]-a)**2-(y[i]-b)**2)/(.008+.5*(a-b)**2)));
 const x=P.avg(support),edge=Math.min(...support.map(Math.abs)),same=support[0]*support[1];
 return {blind:base,full:base.concat([x,x*edge,x*same,same,x*base[2],x*base[3],x*base[4]]),direct:x};
}
function fit(rows,key){
 const p=rows[0].features[key].length,A=ar(p,i=>ar(p+1,j=>i===j?2:0));
 for(const row of rows){
   const x=row.features[key],y=Math.tanh(row.advantage/.006);
   for(let i=0;i<p;i++)for(let j=0;j<=p;j++)A[i][j]+=x[i]*(j===p?y:x[j]);
 }
 for(let i=0;i<p;i++){
    const d=A[i][i];for(let j=i;j<=p;j++)A[i][j]/=d;
    for(let k=0;k<p;k++)if(k!==i){
      const m=A[k][i];for(let j=i;j<=p;j++)A[k][j]-=m*A[i][j];
    }
 }
 return A.map(x=>x[p]);
}
function decide(features,weights,key){
 const z=features[key].reduce((s,x,j)=>s+x*weights[key][j],0);
 return z>=0?'full':'original';
}
module.exports={propose,features,fit,decide};
