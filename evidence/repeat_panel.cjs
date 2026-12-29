'use strict';
const H=require('./design_host.cjs'),I=require('./design.cjs'),D=require('./orientation.cjs'),
 J=require('./polarity_host.cjs'),G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),
 A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function trial(h){
 const start=Date.now();require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id)),out={id:h.id};
 for(const [kind,w] of [['related',cases[0]],['foreign',cases[1]]]){
   const panel=out[kind]={},loss=pred=>P.avg(pred.map((v,j)=>(v-w.truth[j])**2));
   for(const name of ['impact','zero','wire','blind','upfront','wireTwin','wireGuess','wireRestore']){
     const buy=w.instrument(),wrong=cases[2].instrument();
     let first;
     const charged=x=>{
       const answer=buy(x);
       if(first===undefined){
          first=answer;
          if(name==='wireTwin')return wrong(x);
          if(name==='wireGuess')return panel.wire.trace[0].mu;
       }
       return answer;
     };
     const {rows,y,trace}=I.investigate(h,p,charged,name.startsWith('wire')?'wire':name,923133+717*h.id);
     // Only the second choice sees the substitution. The reader always fits on true observations.
     y[8]=first;
     const full=rows.concat(w.follow),Y=y.concat(w.followY);
     const models=G.compile({...h.base,p:{X:p.X,offers:full.slice(8)}},h.rule);
     const d=D.select(models,ar(10),y,rows);
     const g=d.artifact,restart=D.select(models,ar(32),Y,full);
     const fit=(graph,x,v)=>loss(D.cold(graph,x,v,w.query).soft);
     panel[name]={one:fit(g,rows,y),refit:fit(g,full,Y),average:loss(D.average(models,d,w.query)),
       restart:fit(restart.artifact,full,Y),intensity:Math.abs(rows[8][12]),trace,
       tree:JSON.stringify(g.tree)===JSON.stringify(w.tree),site:g.site===w.site};
     if(name.startsWith('wire')){
        assert.deepEqual(trace[0].x,panel.wire.trace[0].x);
        panel[name].trueFirst=first;
        if(name==='wireRestore'){
          assert.deepEqual(trace,panel.wire.trace);
          assert.equal(panel[name].refit,panel.wire.refit);
          assert.equal(panel[name].one,panel.wire.one);
        }
     }
     if(name==='impact'||name==='wire'){
       const other=cases[2].instrument(),cross=y.slice(0,8).concat(rows.slice(8).map(x=>other(x)));
       const wrong=D.select(models,ar(10),cross,rows).artifact;
       assert.deepEqual(D.select(models,ar(10),y,rows).artifact,g);
       panel[name].cross=fit(wrong,full,Y);
     }
   }
   assert.deepEqual(panel.impact.trace[0],panel.upfront.trace[0]);
 }
 for(const name of Object.keys(out.related)){
   const [a,b]=[out.related[name].trace,out.foreign[name].trace];
   assert.deepEqual(a[0].x,b[0].x);
   if(['upfront','blind'].includes(name))assert.deepEqual(a[1].x,b[1].x);
 }
 return {...out,ms:Date.now()-start};
}
if(require.main===module)for(const name of process.argv.slice(2))for(const h of A.read(name))console.log(JSON.stringify(trial(h)));
module.exports={trial};
