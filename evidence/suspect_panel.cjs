'use strict';
const S=require('./suspect.cjs'),L=require('./reliable.cjs'),E=require('./clean_exam.cjs'),
 H=require('./curve_host.cjs'),A=require('./alternatives.cjs'),D=require('./moment_trial.cjs'),
 T=require('./temporal.cjs'),P=require('./prior.cjs'),m=require('./suspect_prior.json');
function scene(i,stress=false){
  const host=i%2?E.corner(i):H.teacher(i,'arc'),{public:p,twins}=host.scenario();
  // Secondary manipulation only. One sensor delivery is paired with
  // a stale output (from a different settled state). No added label.
  if(stress){
    const r=P.rng(5251707+31*i),a=Math.floor(8*r()),b=(a+1+Math.floor(7*r()))%8;
    p.y=p.y.slice();p.y[a]=p.y[b];
    for(const w of twins)w.first=p.y.slice();
  }
  return {host,p,twins};
}
function panel(i,stress=false){
  const start=Date.now(),{host,p,twins}=scene(i,stress),X=p.X.concat(p.offers),q=L.parts(host);
  const read=S.engine(q.repair,p),base=L.build(q.repair,p);
  const methods={ordinary:base.read([]),trim:L.build(q.trim,p).read([]),
    learned:base.read(require('./reliability_weights.json').learn.w,false,.45),
    priorOnly:read({...m.full,rate:0}),generic:read(S.generic),early:read(m.early),full:read(m.full)};
  const out={};
  for(const [name,reader] of Object.entries(methods)){
    out[name]=twins.map((w,j)=>{
      function play(forced){
        const track=[];
        const v=T.play(p,reader,k=>w.replies[k],'info',forced,({state,ids,y})=>{
          const x=ids.map(k=>X[k]),art=A.choose(state.programs,x,y,p.offers);
          track.push(art);
        });
        const final=A.choose(v.art,v.ids.map(k=>X[k]),v.y,p.offers);track.push(final);
        // No query outcomes were accessed until after all decisions.
        const loss=pred=>P.avg(pred.map((z,k)=>(z-w.truth[k])**2));
        const fits=track.map((art,j)=>{
          const x=v.ids.slice(0,8+j).map(k=>X[k]),y=v.y.slice(0,8+j);
          return loss(D.deploy(art,x,y,w.query));
        });
        const all=p.y.concat(w.replies),common=loss(D.deploy(final,X,all,w.query));
        function cold(x,y){
          const a=JSON.parse(JSON.stringify(final)),f=z=>S.value(a.tree,a.ops,z);
          const fit=S.solver(y,m.full)(x.map(f));
          return {loss:loss(w.query.map(z=>fit.a*f(z)+fit.b)),mode:fit.mode,prob:fit.prob};
        }
        return {trees:track.map(t=>t.tree),trace:v.trace,fits,common,
          robust:[cold(v.ids.map(k=>X[k]),v.y),cold(X,all)]};
      }
      const own=play(null);
      if(name==='full')own.fixed=play(out.ordinary[j].trace.map(t=>t[0]));
      return own;
    });
  }
  return {i,stress,lag:twins.map(v=>v.lag),out,ms:Date.now()-start};
}
module.exports={panel,scene};
if(require.main===module)for(let s of process.argv.slice(2))console.log(JSON.stringify(panel(+s,+s>=106128)));
