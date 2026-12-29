'use strict';
const C=require('./clean_read.cjs'),P=require('./prior.cjs'),T=require('./temporal.cjs'),fs=require('node:fs');
function read(){
 const a=T.ar(40,i=>fs.readFileSync(__dirname+'/suspect_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
 if(a.length!==160||a.some((h,i)=>h.i!==106000+i||h.stress!==(i>=128)))throw Error('histories');
 return a;
}
function report(H){
 const methods=['ordinary','trim','learned','priorOnly','generic','early','full','fixed'];
 const pair=C.compare(H.length,106220),report={},loss={},diff={};
 for(const k of methods){
   const sets=H.map(h=>k==='fixed'?h.out.full.map(x=>x.fixed):h.out[k]);
   const m=sets.flat();
   if(m.length!==2*H.length)throw Error(k);
   const series=v=>v.fits.concat(v.common,v.robust.map(x=>x.loss));
   const a=loss[k]=T.ar(8,j=>sets.map(s=>P.avg(s.map(v=>series(v)[j]))));
   report[k]={loss:a.map(P.avg),byShape:[0,1].map(b=>a.map(row=>P.avg(row.filter((x,i)=>i%2===b)))),
     exact:m.filter((v,i)=>C.lag(v.trees[4]).join()===H[i>>1].lag[i%2].join()).length,
     reached:m.filter(v=>v.fits[4]<=.01).length,over:m.filter(v=>v.fits[4]>.1).length};
 }
 const gap=(k,j,l,t)=>pair(loss[k][j].map((v,i)=>v-loss[l][t][i]));
 for(const k of methods){
   if(k!=='full')diff[k+' minus full']=[4,5,6,7].map(j=>gap(k,j,'full',j));
   if(['ordinary','trim','learned'].includes(k))diff[k+' minus generic']=[4,5].map(j=>gap(k,j,'generic',j));
 }
 diff.fixedEffect=[4,5].map(j=>gap('ordinary',j,'fixed',j));
 diff.refit=[4,5].map(j=>gap('full',j,'full',j+2));
 diff.oneLess=gap('trim',4,'full',3);
 const ok=k=>diff[k+' minus full'].slice(0,2).every(x=>x.passed);
 return {report,diff,robust:['ordinary','trim','learned','priorOnly'].every(ok),
  experience:methods.slice(0,6).every(ok),ms:H.reduce((s,h)=>s+h.ms,0)};
}
module.exports={report,read};
if(require.main===module){
 const a=read();console.log(JSON.stringify({primary:report(a.slice(0,128)),stress:report(a.slice(128))},null,2));
}
