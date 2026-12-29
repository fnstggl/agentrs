'use strict';
// All counterfactuals are confined to practice. Fork an identical history
// over every possible next ID, rebuild the winning graph, and grade its
// actual cold predictions on other rows. The practice path is fixed
// before looking at the consequences of alternatives.
const V=require('./value.cjs'),G=require('./polarity_graph.cjs'),P=require('./prior.cjs'),
 H=require('./polarity_host.cjs'),D=require('./polarity_meter.cjs'),A=require('./internal_panel.cjs'),
 {ar}=require('./temporal.cjs'),U=require('./hinge.cjs');
function env(h){
 U.install();
 const {p,cases}=D.family(h.id,H.stream(h.id));
 return {p,cases,models:G.compile({...h.base,p},h.rule)};
}
function practice(h){
 const start=Date.now(),{p,cases:[w,,twin],models}=env(h),X=p.X.concat(p.offers);
 const data=[];
 for(const [i,world] of [w,twin].entries()){
   const allY=p.y.concat(world.replies);
   const loss=y=>P.avg(y.map((v,j)=>(v-world.truth[j])**2));
   const ids=ar(8),y=p.y.slice(),final=new Map();
   for(let step=0;step<8;step++){
     const options=V.choices(models,p,ids,y);
     const policy=['fixed','variance','entropy','reduction'][(i+Math.floor(h.id/4))%4];
     const next=V.pick(options,policy).j;
     const rows=options.map(({j,features})=>{
        const ix=ids.concat(j+8),Y=y.concat(world.replies[j]);
        const g=V.estimate(models,ix,Y).graph;
        const now=loss(G.fit(g,ix.map(a=>X[a]),Y,world.query));
        if(!final.has(g))final.set(g,loss(G.fit(g,X,allY,world.query)));
        return {j,x:features,now,later:final.get(g)};
     });
     data.push({i,step,next,rows});
     ids.push(8+next);y.push(world.replies[next]);
   }
 }
 return {id:h.id,data,ms:Date.now()-start};
}
module.exports={env,practice};
if(require.main===module)for(const f of process.argv.slice(2))for(const h of A.read(f))console.log(JSON.stringify(practice(h)));
