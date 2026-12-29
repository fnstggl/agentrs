'use strict';
// Privileged analysis on the already scored histories. No deployable arm
// ever sees the true graph, geometry, or label indicating a stable case.
const A=require('./internal_panel.cjs'),B=require('./motif_panel.cjs'),P=require('./prior.cjs'),
 S=require('./span_panel.cjs'),K=require('./span_host.cjs'),E=require('./motif_engine.cjs'),
 V=require('./hinge_panel.cjs'),T=require('./temporal.cjs'),F=require('./transit_panel.cjs'),
 L=require('./adapt_panel.cjs'),D=require('./moment_trial.cjs'),W=require('./tied.cjs');
function trace(h,key,r){
 const s=S.source(h,key),{i,g}=F.indices(h.id)[8],tree=T.bind(g,F.clock(h.id)(g)),law=W.world(i).law;
 const same=JSON.stringify(tree)===JSON.stringify(s.tree);
 const host=key==='smooth'?K:B;
 const cases={};
 for(const kind of ['familiar','changed','stable','misleading']){
    const w=host.experiment(h.id,kind,S.seed).worlds[kind==='stable'?kind:r.site];
    const before=r.data[key].record[kind].loss.late.robust;
    let after=before;
    if(!same){
       const v=['original','full'].map(q=>L.evaluate(V.build({...s,tree},q),s.p,w,w.replies).late.robust);
       after=P.avg(w.truth.map((y,j)=>((v[0][j]+v[1][j])/2-y)**2));
    }
    cases[kind]=[before,after];
 }
 const w=host.experiment(h.id,'stable',S.seed).worlds.stable;
 const X=s.p.X.concat(s.p.offers),y=s.p.y.concat(w.replies);
 const rnd=P.rng(477619+71*i),j=-.65+.48*rnd(),k=.17+.48*rnd(),d=rnd()<.5?-1:1;
 const shift=key==='smooth'?K.boundary(i):z=>d*(.36*Math.abs(z-j)-.45*Math.abs(z-k)-.02);
 const st={};
 for(const mode of ['own','exactSmooth','exactSwitch','exactBoth']){
    const predict=(x,source)=>{
      function visit(t){
        if(typeof t==='number')return x[t];
        const a=visit(t[1]),b=visit(t[2]);
        if(t[0]===0)return D.evalNode(['exactSmooth','exactBoth'].includes(mode)?law[0]:s.smooth,a,b);
        if(!['exactSwitch','exactBoth'].includes(mode))return D.evalNode(s.models[source],a,b);
        const [u,v,h]=law[1].split;
        return D.evalNode({left:u*a+v*b>h+shift(v*a-u*b)?law[1].right:law[1].left},a,b);
      }
      return visit(tree);
    };
    const pred=['original','full'].map(name=>{
       const z=x=>predict(x,name),f=E.affine(X.map(z),y);
       return w.query.map(x=>f.a*z(x)+f.b);
    });
    st[mode]=P.avg(w.truth.map((z,j)=>((pred[0][j]+pred[1][j])/2-z)**2));
 }
 return {id:h.id,key,same,tree,chosen:s.tree,cases,stableExactGraphNoEdit:st};
}
for(const f of process.argv.slice(2)){
 const a=A.read(f.replace('adaptbase_','adapt_'));
 for(const [j,h] of A.read(f).entries())for(const k of ['corner','smooth'])console.log(JSON.stringify(trace(h,k,a[j])));
}