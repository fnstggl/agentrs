'use strict';
// Exploratory test of how much can be done with a supplied quadratic basis.
// Hold the graph grammar, timing prior and switch estimate fixed.
const U=require('./pursue.cjs'),F=require('./transit_panel.cjs'),J=require('./probe.cjs'),
 Z=require('./probe_panel.cjs'),R=require('./transit_read.cjs'),P=require('./prior.cjs'),
 fs=require('node:fs');
function control(h){
 const id=h.id,memory=U.remember(h.past.map(t=>t.tree)).mix,gate=Z.switchPart(F.indices(id)[8].i);
 function one(k){
   const env=Z.world(id,k==='shifted'),{p,w}=env;
   const run=J.run({},'ridge',env.meter()),chosen=run.models.at(-1);
   const random=env.reference().slice(0,8);
   const raw=random.reduce((s,[x,y,b])=>J.posterior(s,J.features(x,y),b),J.prior({},'ridge'));
   function deploy(model){
     const ops=[model,gate],v=U.compiler(p,ops).solve(memory)(j=>w.replies[j]);
     F.grade(v,p,w,ops);
     delete v.states;
     return v;
   }
   return {ids:run.trace.map(t=>t.id),ridge:deploy(chosen),random:deploy({left:J.center(raw)})};
 }
 return {id,linked:one('linked'),shifted:one('shifted')};
}
function report(){
 const H=R.read('propagate',900),V=fs.readFileSync(__dirname+'/probe_ridge.jsonl','utf8').trim().split('\n').map(JSON.parse);
 if(V.length!==96||V.some((v,j)=>v.id!==900+j))throw Error('order');
 const gap=R.compare(96,381195),out={};
 for(const k of ['linked','shifted']){
    const d={};
    for(const a of ['scale','eight','full','ridge','random']){
      const v=H.map((h,j)=>h[k].arms[a]||V[j][k][a]);
      d[a]={curve:v.map(s=>P.avg(s.loss)),final:v.map(s=>s.loss[4]),cold:v.map(s=>s.refits[4])};
    }
    function compare(x,y){return Object.fromEntries(Object.keys(d[x]).map(j=>[j,gap(d[x][j],d[y][j])]))}
    out[k]={ids:Array.from(new Set(V.map(v=>v[k].ids.join(',')))),
       ridge:Object.fromEntries(Object.entries(d.ridge).map(([q,v])=>[q,P.avg(v)])),
       random:Object.fromEntries(Object.entries(d.random).map(([q,v])=>[q,P.avg(v)])),
       fullMinusRidge:compare('full','ridge'),ridgeMinusAdaptive:compare('ridge','eight'),
       ridgeMinusScale:compare('ridge','scale'),randomMinusRidge:compare('random','ridge')};
 }
 return out;
}
if(require.main===module){
 const files=process.argv.slice(2);
 if(!files.length)console.log(JSON.stringify(report(),null,2));
 for(const f of files)for(const h of fs.readFileSync(f,'utf8').trim().split('\n').map(JSON.parse))
    console.log(JSON.stringify(control(h)));
}
