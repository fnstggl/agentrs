'use strict';
const H=require('./host'),{share,canonical}=require('./extract'),{identify}=require('./teach');
const {random,stream}=require('../latent_lab/host');
function donors(id){
 const active=[],passive=[];
 for(let n of [1,2]){
  const init=H.practice(id,n),f=H.donor(id,n);
  const ask=(w,s)=>{
   const {w:offer,before}=JSON.parse(s);
   if(w!==offer||!before.length||before.some(b=>b.length!==12))throw Error('forecast');
   return f(w);
  };
  const a=identify(init,ask);
  const r=random(17539*id+n*523),seen=new Set(init.map(z=>z[0])),tape=[];
  while(tape.length<a.log.length){
   const w=stream(r,12);
   if(!seen.has(w)){seen.add(w);tape.push(w)}
  }
  const p=identify(init,ask,tape);
  if(p.log.length!==a.log.length)throw Error('unmatched');
  active.push(a);passive.push(p);
 }
 const bank=share(active),reference=share(passive);
 const truth=canonical(H.primitive(id).map(op=>[...op].map(Number)));
 return {id,active,passive,bank,reference,truth};
}
if(require.main===module)for(let i=1;i<=8;i++)console.log(JSON.stringify(donors(i)));
module.exports={donors};
