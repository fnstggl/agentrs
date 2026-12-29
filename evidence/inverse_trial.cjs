"use strict";
const I=require('./inverse.cjs'),V=require('./inverse_fast.cjs'),P=require('./prior.cjs'),C=require('./carry.cjs');
const names=['straight','bend','ripple'];
function run(i){
  const t=Date.now(),seed=81821+i;
  const worlds=names.map(k=>I.env(i,k));
  const before=Date.now();
  const learned=worlds.map(({L,ops,tasks})=>{
    const start=Date.now(),live=I.learn(L,ops,tasks),second=Date.now();
    const repeat=I.learn(L,ops,tasks.map(()=>tasks[0])),third=Date.now();
    const simple=I.learn(L,ops,tasks,0);
    return {live,repeat,simple,ms:[second-start,third-second,Date.now()-third]};
  });
  const oldtime=Date.now(),old=C.panel(i),after=Date.now();
  const tests=worlds.map(({ops,h,D},j)=>{
    const {live,repeat,simple,ms}=learned[j];
    const bank={live:live.law,repeat:repeat.law,simple:simple.law,first:live.first,
      swapped:learned[j?0:1].live.law,empty:I.construct([])};
    const out={};
    for(const [k,law] of Object.entries(bank)){
      const start=Date.now();
      const r=V.reader(D,ops,I.sample(law,seed)),rows=[];
      let original;
      for(const n of [8,12,32]){
        const X=h.X.slice(0,n),y=h.y.slice(0,n);
        const art=r(X,y);
        if(n===8)original=art;
        rows.push({loss:I.score(art,X,y,h),locked:I.score(original,X,y,h),ids:art.map(v=>D.indexOf(v.tree))});
      }
      out[k]={rows,ms:Date.now()-start};
    }
    const log=a=>({trace:a.trace,fits:a.counter.fits});
    return {shape:names[j],hasSplit:!!ops[1].split,old:old.tests[j].map(s=>s.live[0]),out,ms,
      live:log(live),repeat:log(repeat),simple:log(simple),boundary:{centers:live.law.centers,w:live.law.w}};
  });
  return {i,setup:before-t,earlier:after-oldtime,tests,ms:Date.now()-t};
}
module.exports={run};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(run(+i)));
