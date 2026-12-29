'use strict';
const fs=require('node:fs'),T=require('./temporal.cjs'),L=require('./lag_practice.cjs');
function train(){
  const rows=T.ar(8,j=>fs.readFileSync(__dirname+'/lag_practice_'+j+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
  const start=Date.now();
  const blind=rows.map((h,i)=>{
    if(h.i!==99100+i)throw Error('wrong practice history');
    const {ops,public:p}=T.host(h.i,2),read=T.compile(ops,p,2);
    const state=read(T.ar(8),p.y);
    return {rows:h.rows.map((b,t)=>{
      const f=T.rank(state,T.ar(24).filter(j=>!h.path.slice(0,t).includes(j)));
      return b.map(([,loss,id])=>[f.find(c=>c.id===id).features,loss,id]);
    })};
  });
  return {live:L.fit(rows),blind:L.fit(blind),practice_ms:rows.reduce((s,h)=>s+h.ms,0),components:rows.reduce((s,h)=>s+h.componentFits,0),blind_reconstruction_ms:Date.now()-start};
}
if(require.main===module)console.log(JSON.stringify(train(),null,2));
module.exports={train};
