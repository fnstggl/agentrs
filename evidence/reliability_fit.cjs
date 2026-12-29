'use strict';
// Recover practice using only old purchases and subsequent revealed offers.
// Receiver forecasts and grade labels never appear in the features.
const fs=require('node:fs'),T=require('./temporal.cjs'),L=require('./reliable.cjs'),
 H=require('./curve_host.cjs'),P=require('./prior.cjs');
function practice(i,power=.45){
  const archive=fs.readFileSync(__dirname+'/alternatives_'+Math.floor((i-104200)/8)+'.jsonl','utf8');
  const old=archive.trim().split('\n').map(JSON.parse).find(q=>q.i===i);
  const host=H.teacher(i,old.shape),{public:p,twins}=host.scenario(),rd=L.build(L.parts(host).repair,p);
  const cases=[];
  for(const [b,w] of twins.entries()){
    const paid=old.out.repair[b].own.trace.map(e=>e[0]);
    for(const n of [8,10,12]){
      const idx=T.ar(8).concat(paid.slice(0,n-8).map(j=>j+8)),y=p.y.concat(paid.slice(0,n-8).map(j=>w.replies[j]));
      const unseen=T.ar(24).filter(j=>!idx.includes(j+8));
      const set=new Map();
      for(const q of rd.propose(idx,y,false,power)){
        if(set.has(q.j)){set.get(q.j).count++;continue}
        const loss=P.avg(unseen.map(j=>(rd.value(q,j+8)-w.replies[j])**2));
        set.set(q.j,{count:1,loss,f:q.f});
      }
      cases.push([...set.values()]);
    }
  }
  return {i,cases};
}
function fit(rows,width,flip=false,stable=true){
  const steps=stable?160:60;
  const a=rows.flatMap(r=>r.cases).map(c=>{
    const examples=c.map((q,j)=>({x:q.f.slice(0,width),count:q.count,loss:c[flip?c.length-1-j:j].loss}));
    const total=examples.reduce((s,q)=>s+q.count/(.003+q.loss),0);
    return examples.map(q=>({...q,target:q.count/(.003+q.loss)/total}));
  });
  let w=T.ar(width,()=>0);
  const logs=[];
  for(let step=0;step<steps;step++){
    const grad=w.map(()=>0);let obj=0;
    for(const c of a){
      const l=c.map(q=>w.reduce((s,v,i)=>s+v*q.x[i],0)+Math.log(q.count));
      const m=Math.max(...l),z=Math.log(l.reduce((s,v)=>s+Math.exp(v-m),0))+m;
      for(let j=0;j<c.length;j++){
        const q=c[j],d=Math.exp(l[j]-z)-q.target;
        for(let k=0;k<width;k++)grad[k]+=q.x[k]*d;
        obj-=q.target*(l[j]-z);
      }
    }
    w=w.map((v,j)=>v-(stable ? .025 : .3)*(grad[j]/a.length+.012*v));
    if(step%10===0||step===steps-1)logs.push(obj/a.length);
  }
  return {w,logs};
}
function train(rows,width=14,stable=width===14){
  return {ids:rows.map(r=>r.i),counts:rows.map(r=>r.cases.map(c=>c.length)),
    prior:fit(rows,4,false,stable),early:fit(rows.slice(0,8),width,false,stable),learn:fit(rows,width,false,stable),reverse:fit(rows,width,true,stable)};
}
module.exports={practice,train};
if(require.main===module){
  const narrow=process.argv.includes('narrow');
  const rows=T.ar(64,j=>practice(104200+j,narrow?1:.45));
  console.log(JSON.stringify(train(rows,narrow?13:14,!narrow&&!process.argv.includes('unstable')),null,2));
}
