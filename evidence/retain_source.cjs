'use strict';
// Privileged post hoc component substitution. Not imported by the learner.
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),F=require('./transit_panel.cjs'),
 E=require('./motif_engine.cjs'),P=require('./prior.cjs'),W=require('./tied.cjs'),Z=require('./reconsider_panel.cjs'),
 T=require('./retain_panel.cjs'),D=require('./moment_trial.cjs'),H=require('./retain.cjs');
function audit(h,rec){
 if(h.id!==rec.id)throw Error('history');
 const {i}=F.indices(h.id)[8],{law}=W.world(i),{base}=Z.source(h);
 const r=P.rng(477619+71*i),j=-.65+.48*r(),k=.17+.48*r(),dir=r()<.5?-1:1;
 const [curve,w]=B.specs().learn,L=E.language(rec.tree);
 for(const e of L)if(e)e.curve=curve;
 const out={id:h.id};
 for(const kind of T.kinds){
   const env=B.experiment(h.id,kind,T.seed),v=env.worlds[kind==='stable'?kind:rec.site],q=rec.record[kind].arms.learn.stages[3];
   const X=env.p.X.concat(env.p.offers),Y=env.p.y.concat(v.replies);
   out.correct=JSON.stringify(rec.tree)===JSON.stringify(env.hidden);
   out[kind]={};
   for(const arm of ['same','smooth','gate','both','oracle']){
     if(arm==='oracle'&&kind!=='stable')continue;
     const ops=base.ops.slice();
     if(['smooth','both','oracle'].includes(arm))ops[0]=law[0];
     if(['gate','both','oracle'].includes(arm)){
       // Recover the simulator switch as a local callback of the two node arguments.
       ops[1]={exact:true};
     }
     const model=H.compile({tree:arm==='oracle'?env.hidden:rec.tree,ops},L,w)(arm==='oracle'?[0]:q.list);
     const original=D.evalNode;
     D.evalNode=(op,x,y)=>{
       if(!op.exact)return original(op,x,y);
       const [a,b,c]=law[1].split,z=b*x-a*y;
       return original({left:a*x+b*y>c+dir*(.36*Math.abs(z-j)-.45*Math.abs(z-k)-.02)?law[1].right:law[1].left},x,y);
     };
     let pred;
     try{pred=H.predictions(model,H.fit(model,X,Y),v.query,arm==='oracle'?0:q.best).joint}
     finally{D.evalNode=original}
     const loss=P.avg(Array.from(pred,(x,i)=>(x-v.truth[i])**2));
     if(arm==='same'&&Math.abs(loss-q.cold.joint)>1e-10)throw Error('reconstruction');
     out[kind][arm]=loss;
   }
 }
 return out;
}
if(require.main===module)for(const file of process.argv.slice(2)){
 const h=A.read(file.replace('retain_','history_')),r=A.read(file);
 for(let j=0;j<4;j++)console.log(JSON.stringify(audit(h[j],r[j])));
}
