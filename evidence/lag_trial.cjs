'use strict';
const T=require('./temporal.cjs'),P=require('./prior.cjs'),I=require('./inverse.cjs');
const W=require('./lag_weights.json');
function single(art,X,y,offers){
  // Commit to one executable using only the public pool and paid replies.
  const mean=I.deploy(art,X,y,offers);
  const dist=art.map(q=>P.avg(Array.from(I.deploy([q],X,y,offers),(v,j)=>(v-mean[j])**2)));
  return art[dist.indexOf(Math.min(...dist))];
}
function isolate(t,lag){
  if(typeof t==='number'){lag[t%4]=Math.floor(t/4);return t%4}
  return [t[0],isolate(t[1],lag),isolate(t[2],lag)];
}
function panel(i){
  const start=Date.now(),{public:p,twins,ops,componentFits}=T.host(i);
  const X=p.X.concat(p.offers),read=T.compile(ops,p,3),blind=T.compile(ops,p,1);
  const frozen=read(T.ar(8),p.y),blindOrder=[],free=T.ar(24);
  for(let t=0;t<4;t++){
    const c=T.pick(T.rank(frozen,free),W.blind);
    blindOrder.push(c.id);free.splice(free.indexOf(c.id),1);
  }
  const live=twins.map(w=>T.play(p,read,j=>w.replies[j],W.live));
  const ids=a=>a.trace.map(c=>c[0]);
  if(ids(live[0])[0]!==ids(live[1])[0])throw Error('different first action');
  const tests=twins.map((w,b)=>{
    const all=p.y.concat(w.replies),other=twins[1-b];
    const grade=(a,x,y)=>[I.score([a],x,y,w),I.score([a],X,all,w)];
    const result={};
    function score(k,v){
      const x=v.ids.map(j=>X[j]),q=single(v.art,x,v.y,p.offers);
      result[k]={loss:grade(q,x,v.y),tree:q.tree,trace:v.trace};
      return q;
    }
    const v=live[b],chosen=ids(v),x=v.ids.map(j=>X[j]),buy=j=>w.replies[j];
    const q=score('live',v);
    for(const k of ['variance','info','similar','random','batch'])score(k,T.play(p,read,buy,k));
    score('blind',T.play(p,read,buy,W.live,blindOrder));
    score('crossBuyer',T.play(p,read,buy,W.live,ids(live[1-b])));
    score('memoryless',T.play(p,blind,buy,W.live,chosen));
    const wrong=T.play(p,read,j=>other.replies[j],W.live,chosen);
    const restore=T.play(p,read,buy,W.live,chosen);
    if(JSON.stringify(restore)!==JSON.stringify(v))throw Error('restoration');
    const foreign=single(wrong.art,x,wrong.y,p.offers);
    const ownLag=[],otherLag=[],core=isolate(q.tree,ownLag);
    isolate(foreign.tree,otherLag);
    const swapped={...q,tree:T.bind(core,otherLag)};
    const init=single(v.initial,p.X,p.y,p.offers);
    const restart=single(read(T.ar(32),all).programs,X,all,p.offers);
    const alternatives={fixed:grade(init,x,v.y),wrong:grade(foreign,x,v.y),
      swap:grade(swapped,x,v.y),noDelay:grade({...q,tree:core},x,v.y),
      committee:[I.score(v.art,x,v.y,w),I.score(v.art,X,all,w)]};
    // The host alone compares the chosen delays to the hidden ones.
    return {result,alternatives,ownLag,otherLag,trueLag:w.lag,foreign:foreign.tree,
      locked:init.tree,eight:I.score([init],p.X,p.y,w),restart:I.score([restart],X,all,w)};
  });
  return {i,componentFits,tests,ms:Date.now()-start};
}
module.exports={panel,single,isolate};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i)));
