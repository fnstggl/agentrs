'use strict';
const D=require('./devices'),S=require('./solver'),wire=require('../factors/wire');
const {run}=require('../latent_lab/grow');
for(let id=401;id<=404;id++){
 const {bank}=D.history(id);
 for(let kind of ['binary','ternary','keep','relabel']){
  const f=D.fixture(id,kind);
  for(let n of [8,16,32]){
   const rows=f.words.slice(0,n).map(w=>[w,f.answer(w)]);
   const t=process.cpuUsage(),p=new S.Pool(bank),{fits,levels}=p.add(rows);
   const cost=process.cpuUsage(t),old=wire.restart(bank,rows);
   for(let a of fits){
    const g=S.machine(a);
    if(rows.some(([w,y])=>run(g,w).bits!==y))throw Error('inconsistent');
   }
   console.log(JSON.stringify({id,kind,n,bank,levels,cost,old:old.count,
    raw:fits.length?S.compile(fits[0]):null}));
  }
 }
}
