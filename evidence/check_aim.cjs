"use strict";
const A=require('./aim.cjs'),P=require('./prior.cjs'),F=require('./focus.cjs');
const assert=require('node:assert/strict'),fs=require('node:fs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
function check(data){
  const t=Date.now(),{D,p}=F.priorState(data.i,data.trace);
  let replies=0,sets=0;
  const loss=[];
  for(const [j,test] of data.tests.entries()){
    const h=A.host(data.i,D,Boolean(j));
    for(const [k,row] of Object.entries(test)){
      const buy=h.open(),r=P.rng(63173+67*data.i);
      const point=()=>seq(4,()=>2*r()-1);
      seq(96,point);
      for(const q of row.trace){
        assert.deepEqual(q.x,seq(96,point)[q.k]);
        assert.equal(q.reply,buy(q.x));
        replies++;
      }
      assert.throws(()=>buy([0,0,0,0]));
      const X=h.X.concat(row.trace.map(q=>q.x)),y=h.y.concat(row.trace.map(q=>q.reply));
      // Construct the same final programs without reader's cache.
      const z=P.compile(D,X),ids=F.screen(D,z,y).top;
      const {bank,p:w}=F.grid(D,p,true);
      const m={graph:ids.map(i=>D.graph[i]),bank,G:16,H:1296,N:20736};
      const set=P.exportSet(m,P.fit(m,P.compile(m,X),y,w));
      const mse=P.score(set,X,y,h);
      assert(Math.abs(mse-row.twelve)<1e-11);
      loss.push(mse);sets++;
    }
  }
  return {i:data.i,replies,sets,loss,ms:Date.now()-t};
}
function fixture(){
  const i=90111,{D,p}=F.priorState(i),h=A.host(i,D,true);
  function policy(muted,broken){
    const host=h.open();
    return A.play(D,p,h.X,h.y,x=>host(x)+(broken?3:0),63173+67*i,'project',muted);
  }
  const a=policy(false,false),b=policy(false,true),c=policy(true,false),d=policy(true,true),e=policy(false,false);
  assert.deepEqual(a,e);
  assert.deepEqual(a.before,b.before);
  assert.deepEqual(a.trace[0].x,b.trace[0].x);
  assert.notDeepEqual(a.trace.map(t=>t.k),b.trace.map(t=>t.k));
  assert.deepEqual(c.trace.map(t=>t.k),d.trace.map(t=>t.k));
  assert.notDeepEqual(c.after,d.after);
  console.log('feedback, masking, restoration and redeployment passed');
}
if(require.main===module)for(const f of process.argv.slice(2)){
  if(f==='fixture')fixture();
  else for(const line of fs.readFileSync(f,'utf8').trim().split('\n'))console.log(JSON.stringify(check(JSON.parse(line))));
}
