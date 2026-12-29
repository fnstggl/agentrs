'use strict';
// Fixed final fit. Which 8 responses are available to structural selection?
// All cases see identical 8 initial points and identical eventual 32 rows.
// The data-only baseline spends nothing on active design.
const D=require('./orientation.cjs'),G=require('./polarity_graph.cjs'),A=require('./internal_panel.cjs'),
 J=require('./polarity_host.cjs'),H=require('./design_host.cjs'),P=require('./prior.cjs'),{ar}=require('./temporal.cjs');
function audit(block){
 const start=Date.now(),study=block<24?'design':'repeat',i=block%24;
 const src=A.read(study+'_src_'+i+'.jsonl'),data=A.read(study+'_raw_'+i+'.jsonl');
 require('./hinge.cjs').install();
 const out=[];
 for(const [j,h] of src.entries()){
   const {p,cases}=H.family(h.id,J.stream(h.id)),t={id:h.id};
   for(const [kind,w] of [['related',cases[0]],['foreign',cases[1]]]){
     const pair=data[j][kind].wire.trace.map(q=>q.x),X=p.X.concat(pair,w.follow),Y=p.y.concat(pair.map(w.instrument()),w.followY);
     const m=G.compile({...h.base,p:{X:p.X,offers:X.slice(8)}},h.rule);
     const at=ar(16),passive=ar(8).concat(ar(8,i=>10+i)),prefix=ar(10);
     const pick=ids=>D.select(m,ids,ids.map(i=>Y[i]),X).artifact;
     const loss=(g,a)=>P.avg(D.cold(g,a.map(i=>X[i]),a.map(i=>Y[i]),w.query).soft.map((v,j)=>(w.truth[j]-v)**2));
     const fresh=pick(at),simple=pick(passive),frozen=pick(prefix),initial=pick(ar(8));
     const replay=pick(prefix.concat([8,9,8,9,8,9]));
     const same=pick(ar(8).concat(ar(6,i=>i+10),[8,9]));
     const v=g=>loss(g,ar(32));
     t[kind]={active:loss(fresh,at),passive:loss(simple,passive),active32:v(fresh),passive32:v(simple),
       replay32:v(replay),ignore32:v(frozen),initial32:v(initial),reordered32:v(same),restart32:v(pick(ar(32)))};
     if(Math.abs(t[kind].ignore32-data[j][kind].wire.refit)>1e-9)throw Error('freeze');
   }
   out.push(t);
 }
 return {block,out,ms:Date.now()-start};
}
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(audit(+i)));
module.exports={audit};
