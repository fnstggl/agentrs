'use strict';
function report({trained,early,blind,out}){
 const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
 if(out.length!==128||new Set(out.map(v=>v.seed)).size!==128)throw Error('targets');
 function one(shift,novel){
   const a=out.filter(v=>v.shift===shift&&(novel===null||v.novel===novel));
   if(a.length!==(novel===null?64:32)||a.some((q,i)=>q.profile!==a[i-i%4].profile))throw Error('profile order');
   let state=234907;
   const b=Uint8Array.from({length:10000*a.length},(_,i)=>{
     state=(1664525*state+1013904223)>>>0;
     return (i-i%4)%a.length+(state>>>30);
   });
   const mean=f=>avg(a.map(f)),path=f=>Array.from({length:5},(_,i)=>mean(q=>f(q)[i]));
   const comp=f=>{
     const d=a.map(f),est=new Float64Array(10000);
     for(let t=0,i=0;t<est.length;t++){
       let v=0;for(let j=0;j<a.length;j++)v+=d[b[i++]];est[t]=v/a.length;
     }
     est.sort();
     return {gain:avg(d),lo:est[250],hi:est[9749],better:d.filter(x=>x>1e-10).length,worse:d.filter(x=>x< -1e-10).length};
   };
   const readers={},policies={};
   for(const k in a[0].fixed){
     readers[k]={curve:path(q=>q.fixed[k]),versus:comp(q=>q.fixed[k][4]-q.fixed.learned[4])};
   }
   for(const k of ['value','random','variance','blind']){
     policies[k]={curve:path(q=>q[k].excess),total:path(q=>q[k].total),
       againstStop:Array.from({length:5},(_,i)=>comp(q=>q[k].total[i]-q.active))};
   }
   const stop={probes:mean(q=>q.stop),counts:Array.from({length:5},(_,i)=>a.filter(q=>q.stop===i).length),
     total:mean(q=>q.active),excess:mean(q=>q.value.excess[q.stop]),cost:mean(q=>q.oracle*q.active)};
   const relative=readers.whole.versus.gain/readers.whole.curve[4];
   return {shift,novel,n:a.length,readers,policies,stop,relative,
     combine:readers.whole.versus.lo>0&&(novel!==true||relative>=.2),
     learned:['split','independent','early','flat'].every(k=>readers[k].versus.lo>0),
     saves:Object.values(policies).every(p=>p.againstStop.every(z=>z.lo>0||(!z.better&&!z.worse)))};
 }
 return {trained,early,blind,panels:[false,true].flatMap(s=>[null,true,false].map(n=>one(s,n)))};
}
if(typeof module!=='undefined'){
 module.exports={report};
 if(require.main===module)console.log(JSON.stringify(report(require('./compose_sql_data.json')),null,1));
}
