'use strict';
// Search over wiring and internal response changes together. Never read
// grading inputs. A reply is an external scalar, with one fixed cost.
const R=require('./rewire.cjs'),C=require('./exceptions.cjs'),E=require('./motif_engine.cjs'),
 G=require('./retain.cjs'),B=require('./motif_panel.cjs'),V=require('./hinge_panel.cjs'),
 T=require('./temporal.cjs'),P=require('./prior.cjs');
function grammar(s,which){
 const [curve,w]=B.specs()[which],L=E.language(s.tree);
 const ids=T.ar(L.length).slice(1).sort((a,b)=>w[b]-w[a]||a-b).slice(0,12);
 for(const i of ids)L[i].curve=curve;
 return [0,...ids].map(i=>({path:L[i]?E.addresses(s.tree).indexOf(L[i].at):-1,edit:L[i],mass:w[i]}));
}
function compile(s,which='learn'){
 const X=s.p.X.concat(s.p.offers),roster=grammar(s,which);
 const options=R.mutate(s.tree).map(tree=>{
   const paths=E.addresses(tree);
   const rows=[];
   for(const op of [s.models.original,s.models.full]){
     const base={tree,ops:[s.smooth,op]};
     for(const {path,edit,mass} of roster){
       const fix=edit?{...edit,at:paths[path]}:null;
       const levels=fix?E.levels:[0];
       for(const a of levels)rows.push({v:X.map(x=>E.run(base,fix,a,x)),log:Math.log(mass/levels.length),plain:!fix});
     }
   }
   return {tree,rows};
 });
 function rank(ids,y){
   const at=T.ar(8).concat(ids.map(i=>8+i)),Y=s.p.y.concat(y);
   if(at.length!==Y.length)throw Error('alignment');
   const scores=options.map(({rows})=>{
     let peak=-Infinity,sum=0,base=0,max=-Infinity;
     for(const {v,log,plain} of rows){
       const z=at.map(j=>v[j]);
       C.state(z,Y,log,(_,__,l)=>{
         if(l>peak){sum*=Math.exp(peak-l);peak=l}
         sum+=Math.exp(l-peak);
         if(plain){
            if(l>max){base*=Math.exp(max-l);max=l}
            base+=Math.exp(l-max);
         }
       });
     }
     return [peak+Math.log(sum),max+Math.log(base)];
   });
   const choose=k=>scores.map((a,i)=>[i,a[k]]).sort((a,b)=>b[1]-a[1]||a[0]-b[0]);
   return {joint:choose(0),plain:choose(1)};
 }
 return {trees:options.map(z=>z.tree),rank,paths:options.length*options[0].rows.length};
}
// Build an executable roster for the selected wiring. No calibration
// parameters from the discovery step survive deployment.
function exportGraph(s,tree,ids,y){
 return ['original','full'].map(name=>{
   const e=V.build({...s,tree},name);
   const r=e.e.infer(T.ar(8).concat(ids.map(i=>i+8)),s.p.y.concat(y),e.w);
   return e.pack(G.roster(r.posterior,r.best));
 });
}
function refit(models,p,ids,y,Q){
 const X=p.X.concat(ids.map(i=>p.offers[i])),Y=p.y.concat(y);
 const [a,b]=models.map(m=>C.refit(m,X,Y,Q));
 return a.z.map((v,i)=>(v+b.z[i])*.5);
}
module.exports={compile,exportGraph,refit};
