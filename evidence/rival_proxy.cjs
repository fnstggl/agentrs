'use strict';
// Post-evaluation diagnostic. Compare three definitions of the value of
// the learned and baseline choices. No parameter updates.
const R=require('./rivals.cjs'),E=require('./suspect_panel.cjs'),L=require('./reliable.cjs'),
  D=require('./moment_trial.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),C=require('./clean_read.cjs');
function check(h){
 const {p,twins,host}=E.scene(h.i),ops=L.parts(host).repair,X=p.X.concat(p.offers);
 return h.out.map((v,j)=>{
   const w=twins[j],paid=v.trace.map(t=>t[0]),free=T.ar(24).filter(i=>!paid.includes(i));
   const z=R.example({i:h.i,out:{full:twins.map(()=>({trees:[v.initial,null,null,v.result[-1].tree],trace:v.trace}))}},j,ops,p,w);
   const article=(tree,seq,idx)=>{
     const art={tree,ops},x=p.X.concat(seq.map(i=>p.offers[i])),y=p.y.concat(seq.map(i=>w.replies[i]));
     const loss=idx?P.avg(D.deploy(art,x,y,idx.map(i=>p.offers[i])).map((q,k)=>(q-w.replies[idx[k]])**2)):
                    P.avg(D.deploy(art,x,y,w.query).map((q,k)=>(q-w.truth[k])**2));
     return loss;
   };
   const modes={};
   for(const k of ['base','learn']){
     const id=v.pick[k],idx=free.filter(l=>l!==id),r=v.result[id];
     const prev=article(v.result[-1].tree,paid,idx),post=article(r.tree,paid.concat(id),idx);
     const gain=(x,y)=>Math.log(.002+x)-Math.log(.002+y);
     if(Math.abs(article(r.tree,paid.concat(id),null)-r.loss[0])>1e-10)throw Error('score');
     modes[k]={local:z.gain[free.indexOf(id)],global:gain(prev,post),quality:gain(v.result[-1].loss[0],r.loss[0]),
       mse:v.result[-1].loss[0]-r.loss[0]};
   }
   return modes;
 });
}
function audit(H){
 const cmp=C.compare(192,107220),result={};
 for(const key of ['local','global','quality','mse']){
   const value=k=>H.map(h=>P.avg(h.map(q=>q[k][key])));
   const a=value('learn'),b=value('base');
   result[key]={learn:P.avg(a),base:P.avg(b),delta:cmp(a.map((x,j)=>x-b[j]))};
 }
 return result;
}
if(require.main===module){
 if(process.argv[2]==='read'){
   const data=require('node:fs').readFileSync(__dirname+'/rival_proxy.jsonl','utf8').trim().split('\n').map(JSON.parse);
   if(data.length!==192||data.some((r,j)=>r.i!==107000+j))throw Error('missing');
   console.log(JSON.stringify(audit(data.map(r=>r.modes)),null,2));
 }else {
   const data=require('./rival_read.cjs').read();
   for(const j of process.argv.slice(2))console.log(JSON.stringify({i:data[j].i,modes:check(data[j])}));
 }
}
