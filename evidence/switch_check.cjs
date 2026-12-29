'use strict';
const A=require('./internal_panel.cjs'),V=require('./hinge_panel.cjs'),P=require('./prior.cjs'),
 S=require('./switch_source.cjs'),H=require('./switch_host.cjs'),L=require('./adapt_panel.cjs'),
 R=require('./rewire_check.cjs'),assert=require('node:assert/strict'),U=require('./rewire.cjs');
function check(h,row,deep){
 assert.equal(h.id,row.id);
 const {p,key,kind,cases,which}=H.family(h.id);
 assert.deepEqual([key,kind,which],[row.key,row.kind,row.which]);
 for(const x of p.X)for(let j=0;j<4;j++)assert(x[j]===x[j+4]&&x[j]===x[j+8]);
 const s=deep?S.source(h,key,p):null;
 const names=t=>typeof t==='number'?[t]:names(t[1]).concat(names(t[2]));
 const start=names(cases[0].tree),n=start.findIndex(j=>j%4===which);
 const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const options=U.mutate(row.start);
 let checks=0;
 for(const [i,w] of cases.entries()){
   const v=row.worlds[i],a=v.own;
   assert.deepEqual(v.truth,w.tree);
   assert.deepEqual(w.first,p.y);
   assert.deepEqual(w.query,cases[0].query);
   assert.deepEqual(names(w.tree),start.map((x,t)=>n===t?(x+4*i)%12:x));
   const q=row.worlds[i===0?1:3-i];
   const decide=a.ratio>Math.log(32)?a.first.tree:row.start;
   assert.deepEqual(a.chosen,decide);
   assert.deepEqual(v.out.live,v.out.restored);
   const decisions={kept:row.start,initial:a.first.tree,live:a.chosen,cross:q.own.chosen,best:a.first.best};
   if(deep){
      assert.deepEqual(s.tree,row.start);
      assert.deepEqual(R.propose(s,w.replies.slice(0,8)),a);
   }
   const seen=new Map();
   for(const [arm,t] of Object.entries(decisions)){
      const z=v.out[arm];
      assert.equal(z.correct,eq(t,w.tree));
      assert.equal(z.changed,!eq(t,row.start));
      assert(options.some(u=>eq(t,u)));
      if(seen.has(JSON.stringify(t)))assert.deepEqual(z,seen.get(JSON.stringify(t)));
      else if(deep){
         const pair=['original','full'].map(name=>L.evaluate(V.build({...s,tree:t},name),p,w,w.replies));
         const loss=['early','late'].map(time=>w.truth.reduce((a,y,j)=>a+(y-(pair[0][time].robust[j]+pair[1][time].robust[j])*.5)**2,0)/w.truth.length);
         assert.deepEqual(loss,z.loss);checks+=2;
      }
      seen.set(JSON.stringify(t),z);
   }
 }
 return {id:h.id,deep,checks};
}
for(const f of process.argv.slice(2)){
 const base=A.read(f.replace('switch_','switchbase_'));
 for(const [i,row] of A.read(f).entries())console.log(JSON.stringify(check(base[i],row,(row.id-6100)%12===0)));
}
