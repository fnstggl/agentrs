'use strict';
// Learn from the final loss of a fresh circuit after each candidate
// measurement. The same two matched recipients start with the same prior.
const H=require('./learn_host.cjs'),J=require('./polarity_host.cjs'),
 B=require('./density_belief.cjs'),L=require('./learn_action.cjs'),D=require('./orientation.cjs'),
 A=require('./internal_panel.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function practice(h){
 const start=Date.now();require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id)),rows=[];
 for(let arm=0;arm<2;arm++){
   const w=cases[arm],b=B.build(h,p),buy=w.instrument();
   for(let t=0;t<8;t++){
     const evaluate=L.evaluate(b,p),rng=P.rng(h.id*971+t*17+5008);
     const offers=ar(12,i=>{
       const x=ar(13,()=>2*rng()-1).concat(p.offers[t][13]);
       if(i%4===0)x[12]=0;
       if(i%4===1)x[12]=i<6?1:-1;
       const q=evaluate(x),y=w.fork(t,x);
       const g=b.next(x,y);
       const pred=D.cold(g,b.X.concat([x]),b.Y.concat(y),w.query).soft;
       const loss=P.avg(pred.map((v,j)=>(v-w.truth[j])**2));
       return {q,x,y,loss};
     });
     const behavior=['random','wire','impact','variance'][(Math.floor(h.id/4)+arm)%4];
     const best=behavior==='random'?offers[Math.floor(rng()*offers.length)]:offers.reduce((u,v)=>L.score(u.q,behavior,t)>=L.score(v.q,behavior,t)?u:v);
     const y=buy(best.x);
     if(y!==best.y)throw Error('fork');
     b.next(best.x,y,true);
     rows.push({t,arm,behavior,choice:offers.indexOf(best),samples:offers.map(v=>[...v.q.raw,v.loss])});
   }
 }
 return {id:h.id,rows,ms:Date.now()-start};
}
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(practice(h)));
module.exports={practice};
