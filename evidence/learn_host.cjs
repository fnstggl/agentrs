'use strict';
// New experimental interface. Fix independent readout noise by purchase position.
const P=require('./prior.cjs'),F=require('./transit_panel.cjs'),W=require('./tied.cjs'),
 K=require('./span_host.cjs'),T=require('./temporal.cjs'),D=require('./moment_trial.cjs');
const {ar}=T;
function family(id,context){
 const key=(id%4<2)?'corner':'smooth',kind=(id%8<4)?'familiar':'changed';
 const {i,g}=F.indices(id)[8],lag=F.clock(id)(g),law=W.world(i).law;
 const r=P.rng(5813771+id*107);r();
 const v=P.rng(477619+71*i),j=-.65+.48*v(),k=.17+.48*v(),d=v()<.5?-1:1;
 const shift=key==='smooth'?K.boundary(i):z=>d*(.36*Math.abs(z-j)-.45*Math.abs(z-k)-.02);
 const gain=(r()<.5?1:-1)*(.8+.4*r()),real=()=>2*r()-1,offset=real()*.25;
 // Consume the original three draws to keep steady calibration unchanged.
 r();r();r();
 const fresh=P.rng(917263731+id*41),which=Math.floor(fresh()*4);
 const shifted=id>=17100&&id<17196;
 const depth=1+Math.floor(fresh()*3),mag=(fresh()<.5?-1:1)*(shifted?.2+.75*fresh():.35+.45*fresh());
 const sites=[];
 function walk(t,n){if(typeof t==='number')return;sites.push(n);walk(t[1],2*n);walk(t[2],2*n+1)}
 walk(T.bind(g,lag),1);
 const X=ar(8,()=>{const t=ar(4,real);return t.concat(t,t,0,0)});
 const input=()=>2*fresh()-1;
 const row=j=>ar(12,input).concat(input(),context.test[j+120]);
 const offers=ar(24,row),query=ar(96,j=>row(24+j));
 // The old host generated 24 offers and 96 questions before calibration noise.
 for(let j=0;j<120*13;j++)r();
 const noise=ar(128,()=>.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r()));
 for(let j=8;j<128;j++)noise[j]=.03*Math.sqrt(-2*Math.log(1-fresh()))*Math.cos(2*Math.PI*fresh());
 const cases=ar(3,arm=>{
   const step=(arm===2)!==shifted?1:2,fcode=arm===1?context.other:context.hidden;
   const times=lag.slice();times[which]=(times[which]+step)%3;
   const tree=T.bind(g,times);
   function model(x,t=tree,n=1){
     if(typeof t==='number')return x[t];
     const a=model(x,t[1],n*2),b=model(x,t[2],n*2+1),f=law[t[0]];
     let z=D.evalNode(f,a,b);
     if(f.split){
       const [u,v,h]=f.split;
       z=D.evalNode({left:u*a+v*b>h+shift(v*a-u*b)?f.right:f.left},a,b);
     }
     return n===sites[depth-1]?z+mag*x[12]*fcode(x[13]):z;
   }
   const y=X.concat(offers,query).map((x,j)=>offset+gain*model(x)+noise[j]);
   const extra=P.rng(9090713+73*id),err=.03*Math.sqrt(-2*Math.log(1-extra()))*Math.cos(2*Math.PI*extra());
   function measure(x){
     if(x.length!==14||x.slice(0,12).some((u,j)=>!Number.isFinite(u)||Math.abs(u)>1||u!==x[j%4])||x[12]!==0||x[13]!==0)throw Error('bad intervention');
     return offset+gain*model(x)+err;
   }
   const extraInput=P.rng(15936671+47*id);
   const follow=ar(22,j=>ar(13,()=>2*extraInput()-1).concat(context.test[240+j]));
   const followY=follow.map((x,j)=>offset+gain*model(x)+noise[10+j]);
   function instrument(){
     let paid=0;
     return x=>{
       if(paid>=8||x.length!==14||x.slice(0,13).some(t=>!Number.isFinite(t)||Math.abs(t)>1)
           ||x[13]!==offers[paid][13])throw Error('invalid purchase');
       return offset+gain*model(x)+noise[8+paid++];
     };
   }
   const fork=(step,x)=>{if(x[13]!==offers[step][13]||step>=8||x.slice(0,13).some(a=>!Number.isFinite(a)||Math.abs(a)>1))throw Error('practice');return offset+gain*model(x)+noise[8+step]};
   return {fork,instrument,follow,followY,tree,site:sites[depth-1],first:y.slice(0,8),replies:y.slice(8,32),query,truth:y.slice(32)};
 });
 const y=cases[0].first;
 if(cases.some(w=>w.first.some((a,i)=>a!==y[i])))throw Error('distinguishable');
 return {p:{X,y,offers},cases,key,kind,which};
}
module.exports={family};
