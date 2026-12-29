"use strict";
const {rng}=require('./prior.cjs');
const check=(x,s)=>{if(!x)throw Error(s)};
const sum=x=>x.reduce((u,v)=>u+v,0), avg=x=>sum(x)/x.length;
const finite=x=>Number.isFinite(x)&&x>=0;
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function trace(t){
  check(t.length===4,'budget');
  for(const r of t){
    check(r.x.length===4&&r.x.every(v=>Number.isFinite(v)&&Math.abs(v)<=1),'action');
    check(Number.isFinite(r.reply)&&Number.isFinite(r.mu)&&finite(r.between)&&finite(r.within)
      &&r.spread===r.between+r.within,'prediction');
  }
}
const keys=['live','baseline','spread','random','one','two','rigid','replay','locked'];
function verify(data){
  check(data.length===24,'history count');
  for(const [i,h] of data.entries()){
    check(h.i===90200+i && h.rows.length===3,'history');
    check(h.practice.length===4 && h.belief.length===4,'practice count');
    for(const t of h.practice)trace(t);
    for(const r of h.rows){
      trace(r.trace);
      for(const k of keys) check(r.loss[k].length===6&&r.loss[k].every(finite),'loss');
      check(r.active.length===6&&r.active[0].changed===0&&r.loss.live[0]===r.loss.locked[0],'lock');
      for(const k of ['spread','baseline']){
        const t=r.trials[k]; trace(t.trace);
        check(t.loss.length===5&&t.loss.every(finite)&&t.loss[0]===r.loss[k][0],'restart');
      }
    }
  }
}
function analyze(data){
  verify(data);
  const r=rng(45771);
  const ix=Array.from({length:10000},()=>Array.from({length:24},()=>Math.floor(24*r())));
  function stat(d){
    const p=ix.map(a=>avg(a.map(j=>d[j]))).sort((a,b)=>a-b);
    return {gain:avg(d),low:p[249],high:p[9749],win:d.filter(v=>v>0).length,
      omitBest:(sum(d)-Math.max(...d))/23};
  }
  function report(first,last) {
    const get=fn=>data.map(h=>avg(h.rows.slice(first,last).map(fn)));
    const read=(a,k)=>k.startsWith('own_')?a.trials[k.slice(4)].loss:a.loss[k];
    const out={};
    for(const k of [...keys,'own_spread','own_baseline']){
      const n=read(data[0].rows[0],k).length;
      const delta=(a,f)=>f(read(a,k))-f(a.loss.live);
      const before=x=>x[0],end=x=>x[4],all=x=>avg(x.slice(0,5)),post=x=>avg(x.slice(1,5));
      const losses=Array.from({length:n},(_,j)=>avg(get(a=>read(a,k)[j])));
      out[k]={losses,primary:all(losses),gain:stat(get(a=>delta(a,all))),
        first:stat(get(a=>delta(a,before))),after:stat(get(a=>delta(a,post))),
        final:stat(get(a=>delta(a,end))),additional:stat(get(a=>delta(a,end)-delta(a,before)))};
      if(n===6)out[k].at32=stat(get(a=>delta(a,x=>x[5])));
    }
    const rows=data.flatMap(h=>h.rows.slice(first,last));
    return {scores:out,changedAt12:rows.filter(q=>q.active[4].changed>0).length,
      harmfulMemory:rows.filter(q=>avg(q.loss.live.slice(0,5))>avg(q.loss.baseline.slice(0,5))).length,
      firstActionChanged:rows.filter(q=>!same(q.trace[0].x,q.trials.baseline.trace[0].x)).length,
      overPointOne:rows.filter(q=>q.loss.live[4]>.1).length};
  }
  const aligned=report(0,2), opposite=report(2,3);
  const passes=ks=>ks.every(k=>aligned.scores[k].gain.low>0);
  const distinct=passes(['baseline','replay']),strategy=passes(['spread','random']);
  return {aligned,opposite,distinct,strategy,promote:distinct&&strategy&&passes(['own_baseline','own_spread']),
    histories:data.length,ms:sum(data.map(h=>h.wall)),trainingAndSetupMs:sum(data.map(h=>h.ms)),
    surfaceFits:sum(data.map(h=>h.tries))};
}
module.exports={verify,analyze};
if(require.main===module){
  const d=process.argv.slice(2).flatMap(f=>require('node:fs').readFileSync(f,'utf8').trim().split('\n').map(JSON.parse));
  console.log(JSON.stringify(analyze(d),null,2));
}
