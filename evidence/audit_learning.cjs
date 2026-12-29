"use strict";
const {paired}=require('./paired.cjs');
const mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
function ok(v){if(!v)throw Error('invalid input')}
function same(a,b){ok(JSON.stringify(a)===JSON.stringify(b))}
function finite(x){ok(Number.isFinite(x)&&x>=0);return x}
function inverseTest(H){
  const boot=paired(60317,24);
  same(H.map(h=>h.i),Array.from({length:24},(_,i)=>94600+i));
  const gain=boot(H.map(h=>mean(h.tests.map(t=>t.old[1]-t.out.live.rows[1].loss))));
  ok(Math.abs(gain.lo+.0061774897395984706)<1e-14 && Math.abs(gain.hi-.014769077400198474)<1e-14);
}
function uncertain(H){
  const boot=paired(97761,96);
  same(H.map(h=>h.i),Array.from({length:96},(_,i)=>96800+i));
  const arms=['original','refined','repeat','blank'];
  for(const h of H){
    ok(h.tests.length===3&&h.wrong.length===2);
    for(const t of h.tests){
      same(Object.keys(t),arms);
      for(const {rows} of Object.values(t)){ok(rows.length===3);rows.forEach(finite)}
    }
  }
  const by=(arm,j,which=[0,1,2])=>H.map(h=>mean(which.map(i=>h.tests[i][arm].rows[j])));
  const diff=(a,b)=>a.map((v,i)=>v-b[i]);
  const summary={};
  for(const k of arms){
    const scores=[0,1,2].map(j=>by(k,j));
    const gains=scores.map((v,j)=>boot(diff(v,by('refined',j))));
    summary[k]={loss:scores.map(mean),gains,at12:[0,1,2].map(i=>mean(by(k,1,[i])))};
  }
  const d=diff(by('original',1),by('refined',1));
  const groups={};
  for(const [key,pred] of Object.entries({exact:v=>v===0,error:v=>v>0,missing:v=>v===null})){
    const x=d.filter((_,i)=>pred(H[i].wrong[1]));
    groups[key]={n:x.length,mean:x.length?mean(x):null,worse:x.filter(v=>v<0).length};
  }
  const sequence=H.flatMap(h=>h.tests.map(t=>t.refined.rows));
  return {summary,groups,harms12:sequence.filter(r=>r[1]>r[0]).length,harms32:sequence.filter(r=>r[2]>r[1]).length,
    refine:summary.original.gains[1].pass,practice:summary.repeat.gains[1].pass&&summary.blank.gains[1].pass,
    ms:H.reduce((s,h)=>s+h.ms,0),worst:H[d.indexOf(Math.min(...d))].i,
    best:H[d.indexOf(Math.max(...d))].i};
}
function twins(H,Z){
  const names=['info','variance','random','batch','cross','blank'];
  const boot=paired(70813,48),result={};
  same(H.map(h=>h.i),Array.from({length:48},(_,i)=>95700+i));
  const rows=H.flatMap(h=>h.out);
  const ids=v=>v.trace.map(q=>q.id);
  const canonical=v=>ids(v).sort((a,b)=>a-b).join();
  const contrast=(a,b)=>boot(H.map(h=>mean(h.out.map(t=>a(t)-b(t)))));
  for(const h of H){
    ok(h.out.length===2);
    const [a,b]=h.out.map(t=>t.results);
    same(ids(a.batch),ids(b.batch));
    for(const [r,s] of [[a,b],[b,a]]){
      same(Object.keys(r),names);
      same(ids(r.cross),ids(s.info));
      same(ids(r.blank),ids(r.info));
      same(ids(r.random),[0,1,2,3,4,5,6,7]);
      const seen=new Map();
      for(const [name,v] of Object.entries(r)){
        if(name!=='blank')same(r.info.eight,v.eight);
        ok(new Set(ids(v)).size===8 && v.trace.length===8);
        for(const q of v.trace){
          ok(Number.isInteger(q.id)&&q.id>=0&&q.id<24&&Number.isFinite(q.reply));
          if(seen.has(q.id))same(seen.get(q.id),q.reply);
          seen.set(q.id,q.reply);
        }
        ok(v.trees.length===16&&v.trees.every(j=>Number.isInteger(j)&&j>=0&&j<576));
        for(const k of ['eight','sixteen','locked','common'])finite(v[k]);
      }
    }
  }
  const score=(a,k)=>t=>t.results[a][k];
  for(const k of ['eight','sixteen','common','locked']){
    result[k]={};
    for(const a of names)result[k][a]={loss:mean(rows.map(score(a,k))),gain:contrast(score(a,k),score('info',k))};
  }
  for(const a of ['wrong','crossed','restart']){
    result[a]={loss:mean(rows.map(t=>finite(t[a]))),gain:contrast(t=>t[a],score('info','common'))};
  }
  result.locked16=contrast(score('info','locked'),score('info','sixteen'));
  result.gain16=contrast(score('info','eight'),score('info','sixteen'));
  result.asking=['sixteen','common'].every(k=>names.slice(1,5).every(a=>result[k][a].gain.pass));
  result.revision=result.locked16.pass&&result.wrong.gain.pass&&result.crossed.gain.pass;
  result.memory=['sixteen','common'].every(k=>result[k].blank.gain.pass);
  result.ms=H.reduce((s,h)=>s+h.ms,0);
  result.sameSets=Object.fromEntries(names.map(k=>[k,rows.filter(t=>canonical(t.results.info)===canonical(t.results[k])).length]));
  result.harm=rows.filter(t=>t.results.info.sixteen>t.results.info.eight).length;
  result.noDifference=H.filter(h=>!h.disagreements).length;
  if(Z){
    same(Z.map(z=>z.i),H.map(z=>z.i));
    const v=Z.flatMap(z=>z.out);
    ok(v.length===96);
    v.forEach((q,j)=>{same(q.live,rows[j].results.info.common);same(q.wrong,rows[j].wrong)});
    const post={sameTrees:v.filter(q=>q.sameIds).length};
    for(const [a,b] of [['lockedWrong','locked'],['locked','live'],['cheap','live'],['cheapWrong','cheap']]){
      post[a+' minus '+b]={a:mean(v.map(t=>t[a])),b:mean(v.map(t=>t[b])),gain:boot(Z.map(z=>mean(z.out.map(t=>t[a]-t[b]))))};
    }
    result.exploratory=post;
  }
  return result;
}
module.exports={inverseTest,twins,uncertain};
if(require.main===module){
  const read=(k,n)=>Array.from({length:n},(_,i)=>require('node:fs').readFileSync(__dirname+'/'+k+'_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
  inverseTest(read('inverse',6));
  const checks=require('node:fs').readFileSync(__dirname+'/transfer_twins_check.jsonl','utf8').trim().split('\n').map(JSON.parse);
  console.log(JSON.stringify(twins(read('transfer_twins',12),checks),null,2));
  console.log(JSON.stringify(uncertain(read('uncertain',4)),null,2));
}
