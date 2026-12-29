'use strict';
const H=require('./switch_host.cjs'),S=require('./switch_source.cjs'),R=require('./rewire.cjs'),
 A=require('./internal_panel.cjs'),assert=require('node:assert/strict');
function trial(h){
 const {key,p,cases}=H.family(h.id),s=S.source(h,key,p);
 const trees=R.mutate(s.tree);
 const out=cases.map(w=>{
   const index=t=>trees.findIndex(q=>JSON.stringify(q)===JSON.stringify(t));
   const best=[8,16,24].map(n=>index(R.compare(s.tree,s.smooth,s.models,p.X.concat(p.offers.slice(0,n)),p.y.concat(w.replies.slice(0,n))).best));
   const actual=index(w.tree);
   return {actual,best};
 });
 return {id:h.id,tree:s.tree,out};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(trial(h)));
module.exports={trial};
