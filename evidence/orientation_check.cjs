'use strict';
// Independently integrate the two sign choices by direct enumeration.
// Verify the archived old-policy outcome, exact 1-purchase symmetry,
// continuous reuse weights and deterministic cold refits on both panels.
const H=require('./horizon_host.cjs'),E=require('./motif_engine.cjs'),G=require('./polarity_graph.cjs'),
 P=require('./prior.cjs'),D=require('./orientation.cjs'),J=require('./polarity_host.cjs'),
 A=require('./internal_panel.cjs'),U=require('./value_trust.cjs');
function direct(g,X,Y,target){
 const grid=g.site?E.levels:[0],Z=X.slice(0,8).map(x=>G.run(g,x,0));
 const u=P.avg(Z),c=E.affine(Z,Y.slice(0,8)),s=Math.sqrt((.016+c.err)/11);
 const normal=[-Math.sqrt(3),0,Math.sqrt(3)],density=t=>(1+.25*(t/s)**2)**(-2.5);
 let w=0,z=0,num=0;
 for(const t of grid)for(const h of normal)for(const v of normal){
   const a=c.a+h*s/Math.sqrt(c.d),b=c.b+(c.a-a)*u+v*s/Math.sqrt(8),f=(x,j)=>a*G.run(g,x,j*t)+b;
   const prob=(h?1:4)*(v?1:4),like=(j,k)=>density(Y[8]-f(X[8],j))*density(Y[9]-f(X[9],k));
   const shared=prob*like(1,1),free=prob*(like(1,1)+like(-1,1)+like(1,-1)+like(-1,-1))/4;
   w+=shared;z+=free;
   num+=shared*f(target,1)+free*(f(target,1)+f(target,-1))/2;
 }
 return {prob:w/(w+z),mean:num/(w+z)};
}
function check(i){
 const start=Date.now();require('./hinge.cjs').install();
 const rows=A.read('orientation_'+i+'.jsonl'),sources=A.read('gate_src_'+i+'.jsonl');
 let err=0,total=0;
 function close(a,b){err=Math.max(err,Math.abs(a-b));if(!(err<1e-8))throw Error('mismatch '+a+' '+b)}
 for(const [j,h] of sources.entries()){
   const {p,cases}=H.family(h.id,J.stream(h.id)),X=p.X.concat(p.offers),models=G.compile({...h.base,p},h.rule);
   const r=rows[j];if(r.id!==h.id)throw Error('id');
   for(const [kind,w] of [['related',cases[0]],['foreign',cases[1]]]){
     const z=r[kind],Y=p.y.concat(w.replies);
     const ix=Array.from({length:8},(_,j)=>j).concat(z[2].ids.map(k=>k+8));
     const x=ix.map(k=>X[k]),y=ix.map(k=>Y[k]);
     const g=D.select(models,ix,y,X).artifact;
     const q=direct(g,x,y,w.query[0]),f=D.cold(g,x,y,w.query);
     close(D.estimate(g,x.slice(0,9),y.slice(0,9)).prob,.5);
     close(q.prob,f.prob);close(q.mean,f.soft[0]);close(f.prob,z[2].prob);
     close(P.avg(f.soft.map((v,t)=>(v-w.truth[t])**2)),z[2].soft[0]);
     const b=U.decide(models,z[8].trace.slice(0,2),p).chosen;
     close(P.avg(U.fit(b,x,y,w.query).map((v,t)=>(v-w.truth[t])**2)),z[2].original[0]);
     const fit=D.cold(z[8].artifact,X,Y,w.query);
     close(P.avg(fit.soft.map((v,t)=>(v-w.truth[t])**2)),z[8].soft[1]);
     total++;
   }
 }
 return {i,total,err,ms:Date.now()-start};
}
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(check(+i)));
module.exports={check};
