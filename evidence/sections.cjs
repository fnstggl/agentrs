'use strict';
// Query the boundary of a reusable operation. Choose a section in input
// space before buying observations. No hidden simulation state is available.
const P=require('./prior.cjs'),R=require('./revision.cjs'),T=require('./temporal.cjs'),L=require('./lag_trial.cjs'),I=require('./inverse.cjs');
const {ar}=T;
const median=a=>{a=a.slice().sort((x,y)=>x-y);return .5*(a[(a.length-1)>>1]+a[a.length>>1])};
const value=(p,v)=>P.run([0,0,1],[p],v);
function fit(rows,q,split){
  const surfaces=[0,1].map((branch)=>{
    const d=(branch?q.right:q.left).findLastIndex(x=>x!==0)+1;
    const A=ar(d,i=>ar(d+1,j=>i===j ? .003 : 0));
    for(const [x,y,z] of rows){
      if((x*split[0]+y*split[1]>split[2]?1:0)!==branch)continue;
      const t=[1,x,y,x*y,x*x,y*y,x*x*y,x*y*y,x*x*x,y*y*y];
      for(let i=0;i<d;i++)for(let j=0;j<=d;j++)A[i][j]+=t[i]*(j===d?z:t[j]);
    }
    for(let i=0;i<d;i++){
      const denom=A[i][i];
      for(let k=i;k<=d;k++)A[i][k]/=denom;
      for(let j=0;j<d;j++)if(i!==j){
        const factor=A[j][i];
        for(let k=i;k<=d;k++)A[j][k]-=factor*A[i][k];
      }
    }
    return A.map(v=>v[d]).concat(Array(10-d).fill(0));
  });
  return {left:surfaces[0],right:surfaces[1],split};
}
function design(p){
  if(!p.split)return [];
  const [u,v,h]=p.split;
  const lines=ar(81,i=>(i-40)/40).map(z=>{
    const point=d=>[u*(h+d)+v*z,v*(h+d)-u*z];
    const a={left:p.left},b={left:p.right};
    const side=(d,y)=>Math.abs(y-value(a,point(d)))>Math.abs(y-value(b,point(d)));
    const jump=Math.min(...[-.12,0,.12].map(d=>Math.abs(value(a,point(d))-value(b,point(d)))));
    return {z,point,jump,side};
  }).filter(l=>[-.12,.12].every(d=>l.point(d).every(x=>Math.abs(x)<=1)));
  const chosen=[];
  for(let k=0;k<4;k++){
    const merit=l=>Math.min(.6,l.jump)*Math.min(1,...chosen.map(t=>Math.abs(l.z-t.z)));
    chosen.push(lines.reduce((a,b)=>merit(b)>merit(a)?b:a));
  }
  return chosen;
}
function learn(first,p,buy,batch){
  const rows=first.slice(),markers=[],lines=design(p);
  if(lines.length!==4)throw Error('no estimated boundary');
  for(const {z,point,side,jump} of lines){
    let low=-.12,high=.12;
    const pairs=[];
    for(let j=0;j<8;j++){
      const d=batch ? .12*(2*j/7-1):j===0?low:j===1?high:(low+high)/2;
      const x=point(d),y=buy(x),r=side(d,y);
      rows.push([...x,y]);pairs.push([d,r]);
      if(r)high=Math.min(high,d);else low=Math.max(low,d);
    }
    const lower=Math.max(...pairs.filter(a=>!a[1]).map(a=>a[0]));
    const upper=Math.min(...pairs.filter(a=>a[1]).map(a=>a[0]));
    if(jump>.15&&lower<upper&&Number.isFinite(lower+upper))markers.push([z,(lower+upper)/2]);
  }
  const slopes=[];
  for(const [z,d] of markers)for(const [a,b] of markers)if(z-a>.25)slopes.push((d-b)/(z-a));
  if(!slopes.length)return {model:p,usable:0};
  const m=median(slopes),b=median(markers.map(([z,d])=>d-z*m));
  const [u,v,h]=p.split,t=Math.sqrt(1+m*m);
  return {model:fit(rows,p,[(u-m*v)/t,(v+m*u)/t,(h+b)/t]),usable:markers.length};
}
function histories(i){
  const a=R.histories(i),arms={uniform:a.ops,adaptive:[],batch:[]},meta=[];
  for(const [j,rows] of a.env.practice.entries()){
    const first=rows.slice(0,96),q=R.surface(first);
    const residual=rows.slice(96).map(([x,y,z])=>z-value(a.env.law[j],[x,y]));
    const notes={attempts:q.attempts};
    for(const k of ['adaptive','batch']){
      if(!q.p.split){arms[k].push(a.ops[j]);notes[k]=null;continue}
      let n=0;
      const buy=x=>{
        if(n>=32||x.some(v=>Math.abs(v)>1))throw Error('invalid probe');
        return value(a.env.law[j],x)+residual[n++];
      };
      const z=learn(first,q.p,buy,k==='batch');
      if(n!==32)throw Error('missing probes');
      arms[k].push(z.model);notes[k]=z.usable;
    }
    meta.push(notes);
  }
  return {arms,meta,baselineFits:a.tries};
}
function panel(i){
  const start=Date.now(),{public:p,twins}=T.host(i);
  const {arms,meta,baselineFits}=histories(i);
  const X=p.X.concat(p.offers),out={};
  let common;
  for(const [k,ops] of Object.entries(arms)){
    const read=T.compile(ops,p,3);
    const orders=[];
    out[k]=twins.map((w,b)=>{
      const all=p.y.concat(w.replies);
      const run=(forced=null)=>{
        const v=T.play(p,read,j=>w.replies[j],'info',forced);
        const x=v.ids.map(j=>X[j]),q=L.single(v.art,x,v.y,p.offers);
        return {tree:q.tree,trace:v.trace,loss:[I.score([q],x,v.y,w),I.score([q],X,all,w)]};
      };
      const own=run();orders.push(own.trace.map(z=>z[0]));
      const fixed=common?run(common[b]):own;
      return {own,fixed};
    });
    if(!common)common=orders;
  }
  // Only the evaluator knows the hidden functions and delays.
  const a=R.histories(i),r=P.rng(14700+i*171);
  const test=ar(1024,()=>ar(2,()=>2*r()-1));
  const errors=Object.fromEntries(Object.entries(arms).map(([k,ops])=>[k,ops.map((p,j)=>P.avg(test.map(x=>(value(p,x)-value(a.env.law[j],x))**2)))]));
  return {i,out,meta,baselineFits,errors,lag:twins.map(t=>t.lag),ms:Date.now()-start};
}
module.exports={design,fit,learn,histories,panel};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(panel(+i)));
