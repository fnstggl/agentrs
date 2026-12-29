'use strict';
const A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function read(){
 const files=s=>ar(24,i=>A.read(s+'_'+i+'.jsonl')).flat();
 const rows=files('repeat_raw'),src=files('repeat_src'),base=files('repeatbase');
 for(const r of [rows,src,base])if(r.length!==96||r.some((v,i)=>v.id!==15100+i))throw Error('ids');
 const ms=a=>a.reduce((s,r)=>s+r.ms,0);
 const out={n:rows.length,ms:{test:ms(rows),source:ms(src),base:ms(base)}};
 const rand=P.rng(84005),indices=Uint8Array.from({length:960000},(_,j)=>Math.floor(rand()*24)*4+j%4);
 function compare(x){
   if(!x.every(Number.isFinite))throw Error('loss');
   const m=new Float64Array(10000);
   for(let j=0,k=0;j<m.length;j++){
     let s=0;for(let r=0;r<96;r++)s+=x[indices[k++]];
     m[j]=s/96;
   }
   m.sort();return {gain:P.avg(x),lo:m[250],hi:m[9749],wins:x.filter(v=>v>1e-10).length,losses:x.filter(v=>v< -1e-10).length,
     omitLargest:(P.avg(x)*96-Math.max(...x))/95};
 }
 for(const kind of ['related','foreign','both']){
   const a=out[kind]={mean:{},over:{}},values=f=>rows.map(q=>kind==='both'?(f(q.related)+f(q.foreign))/2:f(q[kind]));
   const metrics=['one','refit','average','restart','tree','site','intensity'];
   for(const name of Object.keys(rows[0].related)){
     const m=a.mean[name]={};
     for(const k of metrics)m[k]=P.avg(values(q=>+q[name][k]));
     if(['wire','impact'].includes(name)){
       m.cross=P.avg(values(q=>q[name].cross));
       a.over[name+'_cross']=compare(values(q=>q[name].cross-q[name].refit));
     }
   }
   for(const other of ['wire','zero','variance','blind','pool','upfront']){
     const [t,c]=other==='wire'?['wire','impact']:['impact',other];
     const v=a.over[t+'_'+c]={};
     for(const k of metrics)v[k]=compare(values(q=>['tree','site'].includes(k)?q[t][k]-q[c][k]:q[c][k]-q[t][k]));
   }
 }
 for(const key of ['related','foreign','both']){
   const z=out[key].over;
   for(const anchor of ['zero','blind','wireTwin','wireGuess','upfront']){
     const v=z['wire_'+anchor]={};
     for(const m of ['one','refit','average','tree','site']){
       const diff=q=>['tree','site'].includes(m)?q.wire[m]-q[anchor][m]:q[anchor][m]-q.wire[m];
       v[m]=compare(rows.map(r=>key==='both'?(diff(r.related)+diff(r.foreign))/2:diff(r[key])));
     }
   }
 }
 out.primary=out.both.over.wire_impact.refit.lo>0&&['related','foreign'].every(k=>['one','refit'].every(t=>out[k].over.wire_impact[t].lo>-.01));
 out.conditional=['impact_blind','impact_upfront'].every(k=>['one','refit'].every(t=>out.both.over[k][t].lo>0));
 out.selective=['wire_zero','wire_blind','wire_wireGuess'].every(k=>['one','refit'].every(t=>out.both.over[k][t].lo>0))&&['one','refit'].every(t=>out.related.over.wire_wireTwin[t].lo>0);
 return out;
}
if(require.main===module)console.log(JSON.stringify(read(),null,1));
module.exports={read};
