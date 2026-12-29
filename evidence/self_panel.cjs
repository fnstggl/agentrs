'use strict';
const H=require('./self_host.cjs'),J=require('./polarity_host.cjs'),B=require('./density_belief.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),L=require('./learn_action.cjs'),
 W=require('./learn_weights.json'),A=require('./internal_panel.cjs'),assert=require('node:assert/strict');
const fingerprint=g=>JSON.stringify([g.tree,g.site]);
function run(h,p,buy,policy){
 const b=B.build(h,p),actions=[],forecasts=[],graphs=[];
 for(let t=0;t<4;t++){
   const q=policy==='passive'?{x:p.offers[t]}:L.design(L.evaluate(b,p),p,t,policy,923133+717*h.id+123*t);
   const y=buy(q.x);
   actions.push(q.x);forecasts.push([q.mu??null,q.variance??null,y]);
   const graph=b.next(q.x,y,true);
   if(t===1||t===3)graphs.push(JSON.parse(JSON.stringify(graph)));
 }
 return {actions,forecasts,graphs,X:b.X,Y:b.Y};
}
function trial(h,weights,details=false){
 const begin=Date.now();
 require('./hinge.cjs').install();
 const shifted=h.id>=22100,block=Math.floor((h.id-(shifted?22100:21100))/4);
 const {p,cases}=H.family(h.id,J.stream(h.id));
 const {ids,...policies}=weights.pupils[block];
 Object.assign(policies,{direct:W.full,blind:W.blind,wire:'wire',variance:'variance',passive:'passive'});
 const row={id:h.id,block,ids};
 for(const [j,name] of ['related','foreign'].entries()){
    const w=cases[j],records=row[name]={},paths=new Map(),graphs=new Map();
    function index(map,k){if(!map.has(k))map.set(k,map.size);return map.get(k)}
    for(const [mode,policy] of Object.entries(policies)){
       const {actions,forecasts,graphs:[a,b],X,Y}=run(h,p,w.instrument(),policy);
       const measure=(g,n)=>{
         const x=n===32?X.concat(p.offers.slice(4)):X.slice(0,n),y=n===32?Y.concat(w.replies.slice(4)):Y.slice(0,n);
         assert.equal(x.length,n);assert.equal(y.length,n);
         const pred=D.cold(g,x,y,w.query).soft;
         const loss=P.avg(pred.map((v,k)=>(v-w.truth[k])**2));assert.ok(Number.isFinite(loss));return loss;
       };
       const record=records[mode]=[measure(a,10),measure(b,12),measure(b,32),index(paths,JSON.stringify(actions)),index(graphs,fingerprint(b))];
       if(details&&['g30','fixed0','founder0','cut0'].includes(mode))record.push({actions,forecasts,graph:[b.tree,b.site]});
    }
 }
 row.ms=Date.now()-begin;return row;
}
if(require.main===module){
 const weights=require('./self_weights.json');
 for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h,weights,h.id%12===4)));
}
module.exports={run,trial};
