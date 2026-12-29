'use strict';
function read(rows){
 const avg=a=>a.reduce((s,x)=>s+x,0)/a.length,arr=(n,f)=>Array.from({length:n},(_,i)=>f(i));
 if(rows.length!==64||rows.some((v,i)=>v.id!==16100+(i>=32?1000:0)+i%32))throw Error('samples');
 return [0,1].map(t=>{
   const R=rows.slice(t*32,t*32+32);
   let seed=715;
   const ix=Uint8Array.from({length:320000},(_,i)=>{seed=(1664525*seed+1013904223)>>>0;return (seed>>>30)*8+i%8});
   function interval(x){
     if(!x.every(Number.isFinite))throw Error('nonfinite');
     const v=new Float64Array(10000);
     for(let i=0,j=0;i<10000;i++){
       let s=0;for(let k=0;k<32;k++)s+=x[ix[j++]];
       v[i]=s/32;
     }
     v.sort();return [avg(x),v[250],v[9749]];
   }
   const points=['same','disjoint','all'],methods=['best','near','cross','crossNear','keep'];
   const panel={n:R.length,draws:R.reduce((s,h)=>s+h.candidates,0)};
   for(const kind of ['related','foreign','both']){
     const keys=kind==='both'?['related','foreign']:[kind];
     const pick=(h,k,j)=>avg(keys.map(u=>avg(h[u][k].map(v=>v[j+1]))));
     const d=(h,j)=>pick(h,'cross',j)-pick(h,'best',j);
     const changed=(h,k,l)=>avg(keys.map(u=>avg(h[u][k].map((v,i)=>+(v[0]!==h[u][l][i][0])))));
     const a=panel[kind]={};
     for(const k of methods)a[k]=arr(3,j=>avg(R.map(h=>pick(h,k,j))));
     a.D=arr(3,j=>interval(R.map(h=>d(h,j))));
     a.interaction=interval(R.map(h=>d(h,1)-d(h,0)));
     a.overlapCost=interval(R.map(h=>pick(h,'best',0)-pick(h,'best',1)));
     a.nearGain=arr(3,j=>interval(R.map(h=>pick(h,'best',j)-pick(h,'near',j))));
     a.changed=avg(R.map(h=>changed(h,'best','near')));
     a.altChanged=avg(R.map(h=>changed(h,'best','cross')));
     const fresh=h=>avg(keys.map(u=>h[u].restart));
     a.restart=avg(R.map(fresh));
     a.restartGain=interval(R.map(h=>pick(h,'best',2)-fresh(h)));
     a.reversal=a.D[0][2]<0&&a.D[1][1]>0&&a.interaction[1]>0;
     a.promote=[0,2].every(i=>a.nearGain[i][1]>0);
   }
   return panel;
 });
}
if(typeof module!=='undefined'){
 module.exports={read};
 if(require.main===module)console.log(JSON.stringify(read(require('./overlap_data.json')),null,1));
}
