'use strict';
// All arms use the same four blocks of input vectors and noise. Only the
// wiring and readout generating the labels differ in the matched comparison.
const I=require('./inverse.cjs'),P=require('./prior.cjs'),R=require('./revision.cjs');
const U=require('./uncertain.cjs'),V=require('./inverse_fast.cjs');
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i));
function practice(i,L,shape){
  const a=R.histories(i),r=P.rng(56131+13*i),shift=()=> (.14+.27*r())*(r()<.5?1:-1);
  const ops=P.move(a.env.law,shift(),shift()),delta=(.25+.25*r())*(r()<.5?-1:1);
  const uses=t=>typeof t!=='number'&&(t[0]===1||uses(t[1])||uses(t[2]));
  const list=L.filter(uses);
  const blocks=seq(4,k=>{
    const g=P.rng(6617100+17*i+k);
    const tree=list[Math.floor(g()*list.length)],gain=(g()<.5?-1:1)*(.7+.7*g()),bias=g()-.5;
    const X=seq(32,()=>seq(4,()=>2*g()-1));
    const noise=seq(32,()=>.03*Math.sqrt(-2*Math.log(1-g()))*Math.cos(2*Math.PI*g()));
    return {tree,gain,bias,X,noise};
  });
  function run(t,x){
    if(typeof t==='number')return x[t];
    const a=run(t[1],x),b=run(t[2],x),p=ops[t[0]];
    if(!p.split||shape==='straight')return P.run([t[0],0,1],ops,[a,b]);
    const [u,v,c]=p.split,z=v*a-u*b;
    const shift=shape==='bend'?delta*(z*z-1/3):delta*.56*Math.sin(4.5*z);
    return P.run([0,0,1],[{...p,split:[u,v,c+shift]}],[a,b]);
  }
  const join=(form,readout)=>blocks.map(({X,noise},j)=>{
    const {tree}=blocks[form?j:0],{gain,bias}=blocks[readout?j:0];
    return {X,y:X.map((x,k)=>gain*run(tree,x)+bias+noise[k])};
  });
  const same=join(false,false);
  return {same,scale:join(false,true),different:join(true,true),
    pooled:[{X:same.flatMap(v=>v.X),y:same.flatMap(v=>v.y)}]};
}
function infer(tasks,L,ops){
  const counter={fits:0},zero={centers:[],w:[0,0,0]};
  const data=tasks.map(h=>I.decode(L.map(t=>h.X.map(x=>I.options(t,x,ops))),h.y,zero,counter));
  return {law:I.construct(data.flatMap(v=>v.cuts)),fits:counter.fits};
}
function panel(i){
  const start=Date.now(),a=R.histories(i),ops=a.ops.map((p,j)=>U.refine(p,a.env.practice[j]));
  const tests=['straight','bend','ripple'].map(shape=>{
    const {tasks,h,L,D}=I.env(i,shape),b=practice(i,L,shape);
    if(JSON.stringify(tasks)!==JSON.stringify(b.different))throw Error('mismatch');
    const first=infer(tasks.slice(0,1),L,ops),repeated=infer(tasks.map(()=>tasks[0]),L,ops);
    const models={first,repeated,same:infer(b.same,L,ops),pooled:infer(b.pooled,L,ops),scale:infer(b.scale,L,ops),different:infer(b.different,L,ops)};
    const out={};
    for(const [k,{law,fits}] of Object.entries(models)){
      const r=V.reader(D,ops,I.sample(law,81821+i));
      const rows=[8,12,32].map(n=>{
        const X=h.X.slice(0,n),y=h.y.slice(0,n);
        return I.score(r(X,y),X,y,h);
      });
      out[k]={rows,fits};
    }
    return out;
  });
  return {i,tests,ms:Date.now()-start};
}
module.exports={practice,infer,panel};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i)));
