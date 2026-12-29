'use strict';
const J=require('./polarity_host.cjs'),H=require('./end_host.cjs'),B=require('./density_belief.cjs'),
 A=require('./internal_panel.cjs'),E=require('./end_action.cjs'),L=require('./learn_action.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
const loss=(g,b,w)=>P.avg(D.cold(g,b.X,b.Y,w.query).soft.map((v,i)=>(v-w.truth[i])**2));
function fork(h,p,w,prefix,choice){
 const b=B.build(h,p),buy=w.instrument();
 let g,now;
 const continuation=[];
 for(let t=0;t<4;t++){
   let x;
   if(t<prefix.length)x=prefix[t].x;
   else if(t===prefix.length)x=choice.x;
   else{
      const old=L.evaluate(b,p),items=E.settings(p,t,h.id).map(x=>{const r=old(x);return {x,f:[r.w,r.raw[12]]}});
      const index=E.pick(items,'wire',t);
      x=items[index].x;continuation.push(index);
   }
   const y=buy(x);
   if(t<prefix.length)assert.equal(y,prefix[t].y);
   g=b.next(x,y,true);
   if(t===prefix.length)now=loss(g,b,w);
 }
 return [now,loss(g,b,w),...continuation];
}
function train(h){
 require('./hinge.cjs').install();
 const ts=Date.now(),{p,cases}=H.family(h.id,J.stream(h.id)),rows=[];
 for(const [arm,w] of cases.slice(0,2).entries()){
   const b=B.build(h,p),prefix=[],buy=w.instrument();
   for(let t=0;t<4;t++){
     const items=E.pool(b,p,t,h.id),rng=P.rng(68395+300*h.id+t);
     const ids=new Set(['wire','clean','variance'].map(k=>E.pick(items,k,t)));
     const extreme=dim=>items.reduce((best,q,j)=>q.f[dim]>items[best].f[dim]?j:best,0);
     ids.add(extreme(4));ids.add(extreme(3));
     while(ids.size<7)ids.add(Math.floor(rng()*items.length));
     const scores=[...ids].map(i=>[i,...items[i].f,...fork(h,p,w,prefix,items[i])]);
     const policy=['wire','clean','variance','impact'][(Math.floor(h.id/8)+arm)%4],action=E.pick(items,policy,t);
     const x=items[action].x,y=buy(x);b.next(x,y,true);prefix.push({x,y});
     rows.push({t,arm,policy,action,scores});
   }
 }
 return {id:h.id,rows,ms:Date.now()-ts};
}
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(train(h)));
module.exports={train};
