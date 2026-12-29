'use strict';
// Keep hypotheses and quadrature online. Use a scale-normalized posterior instead of the
// orientation reader. Integrate independent signs instead of assuming
// the recovered program transfers when buying evidence.
const G=require('./polarity_graph.cjs'),E=require('./motif_engine.cjs'),P=require('./prior.cjs'),
 {ar}=require('./temporal.cjs');
const bell=[[-Math.sqrt(3),1/6],[0,2/3],[Math.sqrt(3),1/6]];
const add=(a,b)=>Math.max(a,b)+Math.log1p(Math.exp(-Math.abs(a-b)));
function build(base,p,rules){
 if(rules.length!==2)throw Error('two rules');
 const X=p.X.slice(),Y=p.y.slice(),libraries=rules.map(rule=>G.compile({...base,p:{X,offers:[]}},rule));
 const models=libraries[0].flatMap((a,i)=>[a,libraries[1][i]]);
 const parts=[],groups=[];
 for(const [id,m] of models.entries()){
   const g=m.graph,ts=g.site?E.levels:[0],steady=m.variants[0],avg=P.avg(steady);
   const f=E.affine(steady,Y),sigma=Math.sqrt((.016+f.err)/11);
   const common=Math.log((g.site?.85/3:.15)/ts.length/2)-.5*Math.log(f.d)-5.5*Math.log(.016+f.err);
   const rows=[];
   for(const [u,wu] of bell)for(const [v,wv] of bell){
     const a=f.a+u*sigma/Math.sqrt(f.d),b=f.b-(a-f.a)*avg+v*sigma/Math.sqrt(8);
     for(const [k,t] of ts.entries()){
       const l=common+Math.log(wu*wv);
       const row={id:id>>1,a,b,k,t,g,sigma,shared:l,other:l};
       parts.push(row);rows.push(row);
     }
   }
   groups.push({g,ts,rows});
 }
 function next(x,y,update=false){
   let high=-Infinity,which=-1,prev;
   for(const [id,{g,ts,rows}] of groups.entries()){
      const z=ts.map(t=>G.run(g,x,t));
      let top=-Infinity,s=0;
      for(const q of rows){
        // Student t with four degrees of freedom. Only the common constant cancels.
        const ll=r=>-Math.log(q.sigma)-2.5*Math.log1p(((y-q.b-q.a*r)/q.sigma)**2/4);
        const left=ll(z[q.k]),right=ll(z[z.length-1-q.k]);
        const a=q.shared+left,b=q.other+add(left,right)-Math.LN2;
        if(update){q.shared=a;q.other=b}
        const m=Math.max(a,b);
        if(m>top){s*=Math.exp(top-m);top=m}
        s+=Math.exp(a-top)+Math.exp(b-top);
      }
      const odds=top+Math.log(s);
      if(id%2===0)prev=odds;
      else {
        const mass=add(prev,odds);
        if(mass>high){high=mass;which=odds>prev?id:id-1}
      }
   }
   if(update){X.push(x);Y.push(y)}
   return groups[which].g;
 }
 function draw(n=48){
   let peak=-Infinity;for(const v of parts)peak=Math.max(v.shared,v.other,peak);
   const w=parts.flatMap(v=>[Math.exp(v.shared-peak),Math.exp(v.other-peak)]);
   const sum=w.reduce((s,t)=>s+t,0);
   let i=0,s=0;
   return ar(n,j=>{
      while(i<w.length-1&&s+w[i]<sum*(j+.5)/n)s+=w[i++];
      return {...parts[i>>1],loose:i%2===1};
   });
 }
 return {X,Y,next,draw};
}
module.exports={build};
