'use strict';
// Post-hoc mechanism challenge, no retraining of the investigator.
// Recreate every live question, then hold wiring fixed across truthful
// and substituted observations. Assess alternatives on the common refit.
const fs=require('node:fs'),T=require('./transfer_twins.cjs'),I=require('./inverse.cjs'),assert=require('node:assert/strict');
const range=n=>Array.from({length:n},(_,i)=>i);
function check(rec){
  const i=rec.i,h=T.host(i),m=T.train(i),read=T.prepare(m,{X:h.X,offers:h.offers});
  const data=h.X.concat(h.offers);
  const start=read(range(8),h.y);
  const counts=new Map();
  for(const a of start.art)counts.set(a.tree,(counts.get(a.tree)||0)+1);
  const graph=Array.from(counts.keys()).sort((a,b)=>counts.get(b)-counts.get(a))[0];
  const locked=T.prepare({...m,graph:[graph]},{X:h.X,offers:h.offers});
  const out=h.twins.map((w,j)=>{
    const all=h.y.concat(w.replies),o=h.twins[1-j],old=rec.out[j].results.info;
    const run=T.play(read,h.y,k=>w.replies[k],'info');
    assert.deepEqual(run.trace,old.trace);
    assert.deepEqual(run.art.map(q=>m.graph.indexOf(q.tree)),old.trees);
    const received=y=>h.y.concat(run.trace.map(q=>y[q.id]));
    const wrong=read(run.idx,received(o.replies)),restore=read(run.idx,received(w.replies));
    assert.deepEqual(restore.art,run.art);
    const grade=a=>I.score(a,data,all,w);
    assert.equal(grade(restore.art),old.common);
    assert.equal(grade(wrong.art),rec.out[j].wrong);
    const fixed=answers=>grade(locked(run.idx,received(answers)).art);
    const sameIds=wrong.art.map(q=>m.graph.indexOf(q.tree)).sort().join()===old.trees.slice().sort().join();
    // Fixed cheap comparator. Pick only between the two practice means,
    // using the modal eight-row graph and the very same bought labels.
    const X=run.idx.map(k=>data[k]);
    const means=[m.bank[0],m.bank[40]].map(law=>({tree:graph,ops:m.ops,law}));
    const choose=y=>{
      const losses=means.map(a=>I.fit(X.map(z=>I.execute(graph,z,m.ops,a.law)),received(y)).loss);
      return grade([means[+(losses[1]<losses[0])]]);
    };
    return {live:old.common,wrong:rec.out[j].wrong,sameIds,locked:fixed(w.replies),lockedWrong:fixed(o.replies),
      cheap:choose(w.replies),cheapWrong:choose(o.replies)};
  });
  return {i,out};
}
for(const p of process.argv.slice(2)){
  for(const s of fs.readFileSync(p,'utf8').trim().split('\n'))console.log(JSON.stringify(check(JSON.parse(s))));
}
