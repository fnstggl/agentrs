'use strict';
// Cache only the learner's estimates. Keep targets and hidden structures
// out of the cache. A recovered sensor law is needed for every arm.
const S=require('./switch_source.cjs'),H=require('./polarity_host.cjs'),
 W=require('./polarity.cjs'),D=require('./polarity_meter.cjs'),A=require('./internal_panel.cjs');
function prepare(h){
 const start=Date.now(),env=H.stream(h.id),{p,key}=D.family(h.id,env);
 const {smooth,models,tree}=S.source(h,key,p),rule=W.learn(env.practice).best;
 return {id:h.id,base:{smooth,models,tree},rule,ms:Date.now()-start};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(prepare(h)));
module.exports={prepare};
