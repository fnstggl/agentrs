'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),E=require('./motif_engine.cjs'),
 R=require('./retain_panel.cjs'),M=require('./motif.cjs'),P=require('./prior.cjs'),H=require('./retain.cjs');
function check(h,v){
 const {b,p,engines}=R.setup(h);
 let count=0,max=0;
 const eq=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error('replay '+h.id)};
 const near=(x,y)=>{let d=Math.abs(x-y)/(1+Math.abs(y));if(!(d<1e-8))throw Error([h.id,x,y]);count++;max=Math.max(d,max)};
 eq(h.id,v.id);eq(b.tree,v.tree);
 for(const k of R.kinds){
   const w=B.experiment(h.id,k,R.seed).worlds[k==='stable'?k:v.site],r=v.record[k];
   eq(p.y,w.first);
   const mse=q=>P.avg(q.map((z,i)=>(z-w.truth[i])**2)),prefix=E.fresh(b,null,false,p.X,p.y,w.query);
   near(mse(prefix),r.no);
   for(const a of ['learn','early','old','grid']){
     const {e,w:prior}=engines[a==='grid'?'learn':a],{ids,stages}=r.arms[a];
     if(new Set(ids).size!==8||ids.some(i=>i<0||i>=24))throw Error('purchase');
     if(a==='grid')eq(ids,[0,1,2,3,4,5,6,7]);
     if(a==='learn'){
       for(const n of [1,8]){
         const t=e.solve(j=>w.replies[j],null,prior,'info',n);
         eq(ids.slice(0,n),t.trace.map(z=>z[0]));
       }
     }
     for(const {n,best,list,loss,cold} of stages){
       const rows=ids.slice(0,n),X=p.X.concat(rows.map(i=>p.offers[i])),Y=p.y.concat(rows.map(i=>w.replies[i]));
       const state=e.infer([0,1,2,3,4,5,6,7,...rows.map(j=>8+j)],Y,prior);
       eq(list,H.roster(state.posterior,state.best));eq(best,state.best);
       function grade(X,Y,s){
         const single=E.fresh(b,e.L[best],false,X,Y,w.query);
         near(mse(single),s.map);
         if(a!=='learn'&&n!==1)return;
         // Evaluate via the changed node and path to root. Refit with centered
         // features. Form probabilities for each (edit, amplitude) directly.
         const options=[],mu=P.avg(Y);
         for(const j of list){
           const desc=e.L[j],levels=j?E.levels:[0],weight=prior?prior[j]:(j?.8/(e.L.length-1):.2);
           const path=x=>j?M.encode(b,desc,x):E.run(b,null,0,x);
           const evaluate=(z,t)=>j?M.apply(z,t,desc.curve):z;
           const fit=X.map(path),ask=w.query.map(path);
           for(const t of levels){
             const v=fit.map(x=>evaluate(x,t)),m=P.avg(v),d=v.reduce((s,z)=>s+(z-m)**2,.003);
             const slope=v.reduce((s,z,i)=>s+(z-m)*(Y[i]-mu),0)/d;
             const err=v.reduce((s,z,i)=>s+(Y[i]-mu-slope*(z-m))**2,.003*slope*slope);
             const prob=weight/levels.length/Math.sqrt(d)/Math.pow(.016+err,(Y.length+3)/2);
             options.push({j,prob,err,y:ask.map(x=>mu+slope*(evaluate(x,t)-m))});
           }
         }
         const average=arr=>{
           const scale=arr.reduce((s,z)=>s+z.prob,0);
           return w.query.map((_,i)=>arr.reduce((s,z)=>s+z.prob*z.y[i],0)/scale);
         };
         near(mse(average(options)),s.joint);
         if(a==='learn'){
            near(mse(average(options.filter(z=>z.j===best))),s.hardTree);
            near(mse(average(list.map(j=>{
              const g=options.filter(z=>z.j===j);
              return {prob:g.reduce((s,z)=>s+z.prob,0),y:g.reduce((l,r)=>l.err<=r.err?l:r).y};
            }))),s.hardScale);
            near(mse(options[0].y),s.keep);
            near(mse(single.map((x,i)=>(x+prefix[i])/2)),s.half);
         }
       }
       grade(X,Y,loss);
       if(n===8)grade(p.X.concat(p.offers),p.y.concat(w.replies),cold);
     }
   }
 }
 return {id:h.id,count,max};
}
module.exports={check};
if(require.main===module)for(const file of process.argv.slice(2)){
 const h=A.read(file.replace('retain_','history_')),r=A.read(file);
 if(h.length!==4||r.length!==4)throw Error('records');
 for(let j=0;j<4;j++)console.log(JSON.stringify(check(h[j],r[j])));
}
