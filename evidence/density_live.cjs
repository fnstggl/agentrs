'use strict';
const H=require('./density_host.cjs'),J=require('./polarity_host.cjs'),B=require('./density_belief.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),L=require('./learn_action.cjs'),
 W=require('./learn_weights.json'),C=require('./density.cjs'),assert=require('node:assert/strict');
const key=g=>JSON.stringify([g.tree,g.site]);
function acquire(h,p,buy,proper,mode){
 const active=B.build(h,p,proper),old=B.build(h,p,!proper);
 const trace=[],picks=[];
 for(let t=0;t<4;t++){
   const q=L.design(L.evaluate(active,p),p,t,mode==='blind'?W.blind:W.full,923133+717*h.id+123*t);
   const response=buy(q.x);
   trace.push({x:q.x,forecast:q.mu,sd:Math.sqrt(q.variance),response});
   picks.push([active.next(q.x,response,true),old.next(q.x,response,true)]);
 }
 return {trace,picks};
}
function trial(h){
 require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id)),row={id:h.id};
 for(const [j,name] of ['related','foreign'].entries()){
   const w=cases[j],r=row[name]={};
   const mse=v=>P.avg(v.map((a,i)=>(w.truth[i]-a)**2));
   const start=Date.now();
   for(const mode of ['old','proper','blind']){
     const proper=mode!=='old',run=acquire(h,p,w.instrument(),proper,mode);
     const x=run.trace.map(q=>q.x),y=run.trace.map(q=>q.response);
     const read=C.read(h,p,x,y),id=proper?read.corrected:read.previous,alt=proper?read.previous:read.corrected;
     assert.equal(key(read.bank[id].graph),key(run.picks[3][0]));
     assert.equal(key(read.bank[alt].graph),key(run.picks[3][1]));
     const refit=(g,n)=>{
       const take=Math.min(4,n);
       return mse(D.cold(JSON.parse(JSON.stringify(g)),p.X.concat(x.slice(0,take),p.offers.slice(4,n)),p.y.concat(y.slice(0,take),w.replies.slice(4,n)),w.query).soft);
     };
     const g=run.picks[3][0];
     r[mode]={id,alt,first:refit(run.picks[0][0],1),four:refit(g,4),other:refit(run.picks[3][1],4),late:refit(g,24)};
     if(mode==='proper'){
       const cross=C.read(h,p,x,x.map(cases[j+2].instrument()));
       r[mode].cross=refit(cross.bank[cross.corrected].graph,4);
       r[mode].crossLate=refit(cross.bank[cross.corrected].graph,24);
       r[mode].graph=[g.tree,g.site];r[mode].trace=run.trace;
       const restart=C.read(h,p,x.concat(p.offers.slice(4)),y.concat(w.replies.slice(4)));
       r[mode].restart=refit(restart.bank[restart.corrected].graph,24);
       r[mode].oldRestart=refit(restart.bank[restart.previous].graph,24);
     }
   }
   r.ms=Date.now()-start;
 }
 assert.deepEqual(row.related.proper.trace[0].x,row.foreign.proper.trace[0].x);
 return row;
}
if(require.main===module){
 const fs=require('node:fs');
 for(const n of process.argv.slice(2))for(const s of fs.readFileSync(n,'utf8').trim().split('\n'))console.log(JSON.stringify(trial(JSON.parse(s))));
}
module.exports={trial,acquire};
