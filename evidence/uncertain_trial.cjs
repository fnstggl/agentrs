'use strict';
const I=require('./inverse.cjs'),V=require('./inverse_fast.cjs'),R=require('./revision.cjs'),U=require('./uncertain.cjs'),P=require('./prior.cjs');
function pass(ops,L,tasks){
  const counter={fits:0},prior={w:[0,0,0],centers:[]};
  const data=tasks.map(h=>I.decode(L.map(t=>h.X.map(x=>I.options(t,x,ops))),h.y,prior,counter));
  if(counter.fits!==9216)throw Error('budget');
  return I.construct(data.flatMap(v=>v.cuts));
}
function panel(i){
  const start=Date.now(),a=R.histories(i);
  const raw=a.ops,refined=raw.map((p,j)=>U.refine(p,a.env.practice[j]));
  const tests=['straight','bend','ripple'].map(shape=>{
    const {tasks,h,L,D}=I.env(i,shape);
    const out={};
    for(const k of ['original','refined','repeat','blank']){
      const begin=Date.now(),ops=k==='original'?raw:refined;
      const law=k==='blank'?I.construct([]):pass(ops,L,k==='repeat'?tasks.map(()=>tasks[0]):tasks);
      const read=V.reader(D,ops,I.sample(law,81821+i));
      const rows=[8,12,32].map(n=>{
        const x=h.X.slice(0,n),y=h.y.slice(0,n),art=read(x,y);
        return I.score(art,x,y,h);
      });
      out[k]={rows,ms:Date.now()-begin};
    }
    return out;
  });
  // Diagnostic after prediction only. Account for sign orientation.
  const wrong=raw.map((p,j)=>!p.split||!a.env.law[j].split?null:a.env.practice[j].filter(([x,y])=>{
    const s=([u,v,h])=>u*x+v*y>h;
    return s(p.split)!==s(a.env.law[j].split);
  }).length).map(n=>n===null?null:Math.min(n,128-n));
  return {i,tests,wrong,ms:Date.now()-start};
}
module.exports={pass,panel};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i)));
