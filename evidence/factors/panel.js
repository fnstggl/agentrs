'use strict';
const {donors}=require('./donors'),{scene}=require('./host');
const {compare,cpu}=require('./study');
function panel(id,d,other,kind){
 const {initial,answer,words}=scene(id,kind);
 let used=new Set(words.slice(0,8)),opened=false;
 const offers=[];
 function ask(w,commit){
  if(opened||used.has(w)||used.size>=16||words.slice(16).includes(w)||!/^([0-5]){12}$/.test(w))throw Error('purchase');
  const e=JSON.parse(commit);
  if(e.w!==w||e.prior.some(y=>!/^[01]{12}$/.test(y)))throw Error('commit');
  offers.push(commit);used.add(w);return answer(w);
 }
 // Later words are reserved to prevent duplicate charges. Only the
 // external passive learner sees passive replies. No future labels here.
 const passive=()=>{
  if(used.size!==16)throw Error('passive');
  return words.slice(8,16).map(w=>[w,answer(w)]);
 };
 const late=()=>{
  if(opened||used.size!==16)throw Error('late');
  opened=true;return words.slice(16).map(w=>[w,answer(w)]);
 };
 const start=cpu();
 const result=compare(d.bank,other.bank,initial,ask,words.slice(8),passive,late);
 if(!opened||result.live.log.some(({y,...e},i)=>JSON.stringify(e)!==offers[i]))throw Error('clock');
 return {id,kind,...result,us:cpu()-start};
}
if(require.main===module){
 const first=Number(process.argv[2]),n=Number(process.argv[3]);
 const history=[];
 for(let id=first;id<first+n;id++){
  const t=cpu();const d=donors(id);d.us=cpu()-t;history.push(d);
  console.log(JSON.stringify({training:d}));
 }
 for(let [i,d] of history.entries())for(let k of ['two','three','keep','relabel']){
  console.log(JSON.stringify(panel(d.id,d,history[(i+1)%history.length],k)));
 }
}
module.exports={panel};
