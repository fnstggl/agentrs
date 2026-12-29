'use strict';
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),
 E=require('./motif_engine.cjs'),P=require('./prior.cjs'),M=require('./motif.cjs'),
 G=require('./hinge.cjs'),Z=require('./hinge_panel.cjs'),D=require('./moment_trial.cjs');
const basic=D.evalNode,S=require('./span_panel.cjs'),K=require('./span_host.cjs'),
 F=require('./transit_panel.cjs'),W=require('./tied.cjs'),T=require('./temporal.cjs');
function smoothReplay(id,row){
 const {i,g}=F.indices(id)[8],rng=P.rng(83411+i*99),{law,practice}=W.world(i);
 const [amp,omega,alpha,beta,angle]=[.075+.085*rng(),1.8+2.2*rng(),2*Math.PI*rng(),.025+.035*rng(),2*Math.PI*rng()];
 const fn=(x,y)=>{
   const [a,b,h]=law[1].split,t=x*b-y*a;
   const side=a*x+b*y>h+amp*Math.sin(omega*t+alpha)+beta*Math.cos((omega+1.4)*t+angle);
   return basic({left:side?law[1].right:law[1].left},x,y);
 };
 const ch=K.build(id),buy=ch.channel.budget();
 function near(a,b){if(!(Math.abs(a-b)<1e-9))throw Error('world '+id)}
 for(let j=0;j<128;j++){
   const [x,y,z]=practice[1][j],d=z-basic(law[1],x,y);
   const [u,v]=j<96?[x,y]:[Math.sin(j),Math.cos(2*j)];
   near(j<96?ch.channel.rows[j][2]:buy([u,v]),fn(u,v)+d);
 }
 for(const [j,,,v] of row.trace)near(ch.read(j),v);
 const p=K.experiment(id,'stable',S.seed),q=B.experiment(id,'stable',S.seed);
 if(JSON.stringify([p.p.X,p.p.offers,p.worlds.stable.query])!==JSON.stringify([q.p.X,q.p.offers,q.worlds.stable.query]))throw Error('inputs');
 const u=P.rng(S.seed+id*5311),gain=(u()<.5?1:-1)*(.8+.4*u()),bias=(u()*2-1)*.25;
 u();u();u();u();for(let j=0;j<32*12+96*14;j++)u();
 const hidden=T.bind(g,F.clock(id)(g));
 const run=(t,x)=>{
   if(typeof t==='number')return x[t];
   const a=run(t[1],x),b=run(t[2],x);return t[0]?fn(a,b):basic(law[0],a,b);
 };
 const w=p.worlds.stable,Y=w.first.concat(w.replies,w.truth);
 p.p.X.concat(p.p.offers,w.query).forEach((x,j)=>{
   const noise=.03*Math.sqrt(-2*Math.log(1-u()))*Math.cos(2*Math.PI*u());
   near(Y[j],bias+gain*run(hidden,x)+noise);
 });
}
function independent(q,x,y){
 if(!q.segments)return basic(q,x,y);
 const [u,v,h]=q.split,k=v*x-u*y;
 let d=u*x+v*y-h-q.segments[0]-k*q.segments[1];
 for(let j=3;j<q.segments.length;j+=2)if(k>q.segments[j])d-=q.segments[j-1]*(k-q.segments[j]);
 return basic({left:d>0?q.right:q.left},x,y);
}
function check(h,v,key){
 const row=v.data[key],s=S.source(h,key);let max=0,count=0;
 const eq=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error('record '+h.id)};
 const near=(a,b)=>{const d=Math.abs(a-b)/(1+Math.abs(b));if(!(d<1e-8))throw Error([h.id,a,b]);max=Math.max(max,d);count++};
 eq(v.id,h.id);eq(row.trace,s.trace);if(key==='smooth')smoothReplay(h.id,row);eq(s.tree,row.tree);eq(s.models,row.models);eq(s.count,128);
 for(const name of Object.keys(s.models)){
   const eng=Z.build(s,name);
   for(const k of Object.keys(row.record)){
     const env=(key==='smooth'?K:B).experiment(h.id,k,S.seed),w=env.worlds[k==='stable'?k:v.site];
     eq(s.p,env.p);eq(w.first,s.p.y);
     for(const key of name==='full'?['full','fixed']:[name]){
       const r=row.record[k][key];
       if(key==='fixed')eq(r.ids,row.record[k].original.ids);
       if(r.ids.length!==8||new Set(r.ids).size!==8||r.ids.some(j=>j<0||j>=24))throw Error('ids');
       if(key==='full'||key==='original')eq(Z.execute(eng,s.p,j=>w.replies[j],null),{ids:r.ids,stages:r.stages});
       // Rebuild forecasts through an independent branch predicate and
       // a path-based splice evaluator. Share the amplitude grid.
       D.evalNode=independent;
       try{
         for(const [i,j] of [[0,1],[3,4],[3,5]]){
           const stage=r.stages[i],ids=j===5?Array.from({length:24},(_,i)=>i):r.ids.slice(0,stage.n);
           const X=s.p.X.concat(ids.map(q=>s.p.offers[q])),y=s.p.y.concat(ids.map(q=>w.replies[q]));
           const mu=P.avg(y),pred=new Float64Array(96);
           let mass=0;
           for(const idx of stage.list){
             const edit=eng.e.L[idx],path=x=>idx?M.encode(eng.b,edit,x):E.run(eng.b,null,0,x);
             const train=X.map(path),test=w.query.map(path),levels=idx?E.levels:[0];
             for(const t of levels){
               const z=a=>idx?M.apply(a,t,edit.curve):a;
               const v=train.map(z),m=P.avg(v),d=v.reduce((a,b)=>a+(b-m)**2,.003);
               const slope=v.reduce((a,b,i)=>a+(b-m)*(y[i]-mu),0)/d;
               const err=v.reduce((a,b,i)=>a+(y[i]-mu-slope*(b-m))**2,.003*slope*slope);
               const wgt=eng.w[idx]/levels.length/Math.sqrt(d)/Math.pow(.016+err,(y.length+3)/2);
               mass+=wgt;
               for(let n=0;n<96;n++)pred[n]+=wgt*(mu+slope*(z(test[n])-m));
             }
           }
           near(P.avg(Array.from(pred,(x,i)=>(x/mass-w.truth[i])**2)),j===5?r.cold:r.loss[j]);
         }
       }finally{G.install()}
     }
   }
 }
 return {id:h.id,key,count,max};
}
if(require.main===module)for(const file of process.argv.slice(2)){
 const h=A.read(file.replace('span_','spanbase_')),v=A.read(file);
 if(h.length!==4||v.length!==4)throw Error('records');
 for(let i=0;i<4;i++)for(const key of ['corner','smooth'])console.log(JSON.stringify(check(h[i],v[i],key)));
}
