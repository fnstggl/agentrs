'use strict';
const {identify}=require('./teach'),H=require('./host'),W=require('./wire'),{device}=require('./coupled_host');
const {baseline}=require('./study');
function trial(id){
 const first=H.practice(id,1),d=identify(first,H.donor(id,1));
 const codes=d.learned.map(([k])=>k);
 const variety=k=>new Set(k.split('/')).size;
 const bank=codes.sort((a,b)=>variety(b)-variety(a)||(a<b?-1:1)).slice(0,1);
 const {answer,probes}=device(id),seen=new Set(probes.slice(0,8)),events=[];
 const data=words=>words.map(w=>[w,answer(w)]);
 const ask=(w,msg)=>{
  const r=JSON.parse(msg);
  if(seen.has(w)||seen.size>=16||w!==r.w||probes.slice(16).includes(w))throw Error('purchase');
  events.push(r);seen.add(w);return answer(w);
 };
 const active=W.live(bank,data(probes.slice(0,8)),probes.slice(8),ask);
 if(events.length!==8)throw Error('count');
 const {raw,rows}=active,bills={};
 function save(name,{raw:g,...rest}){raw[name]=g;bills[name]=rest}
 save('cold',W.restart(bank,rows));save('reverse',W.restart(bank,rows.slice().reverse()));
 save('passive',W.restart(bank,data(probes.slice(0,16))));
 save('flat',baseline(rows));
 const late=data(probes.slice(16));
 save('all',W.restart(bank,rows.concat(late)));
 return {id,d,bank,...active,bills,late};
}
if(require.main===module)for(let id=301;id<=308;id++)console.log(JSON.stringify(trial(id)));
module.exports={trial};
