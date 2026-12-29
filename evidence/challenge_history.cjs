'use strict';
const Z=require('./challenge_panel.cjs');
for(const id of process.argv.slice(2)){
 const t=Date.now(),h=Z.history(+id);console.log(JSON.stringify({...h,ms:Date.now()-t}));
}
