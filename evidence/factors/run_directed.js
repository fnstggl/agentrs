'use strict';
// First launch at f53172a4 stopped at coupled_host.js:24 before the
// first recipient was initialized. TypeError: H.tape is not a function.
// host.js defines but does not export tape. Install that exact helper
// in this process only. No changes to acquisition or learning.
const {random,stream}=require('../latent_lab/host');
function tape(seed,n,len){
 const r=random(seed),seen=new Set();
 while(seen.size<n)seen.add(stream(r,len));
 return [...seen];
}
require('./host').tape=tape;
const {trial}=require('./directed');
for(let id=301;id<=308;id++)console.log(JSON.stringify(trial(id)));
