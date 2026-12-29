'use strict';
// Independent check of the environment. These observations never enter training.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),E=require('./clean_exam.cjs'),
      B=require('./reliability_exam.cjs'),W=require('./tied.cjs');
function test(i){
  const env=W.world(i),law=env.law,base=T.host(i),newHost=E.corner(i),
    actual=newHost.scenario(),old=B.corner(i).scenario();
  const plain=E.direct(i,(t,x)=>P.run(t,law,x));
  if(JSON.stringify(plain.twins)!==JSON.stringify(base.twins)||
    JSON.stringify(plain.public)!==JSON.stringify(base.public))throw Error('zero intervention');
  const r=P.rng(477619+71*i),left=.48*r()-.65,right=.48*r()+.17,sign=r()<.5?-1:1;
  // Compare the measured distance to the original boundary with the
  // displacement, then evaluate a single selected polynomial.
  function expected(t,x){
    if(typeof t==='number')return x[t];
    const a=expected(t[1],x),b=expected(t[2],x),m=law[t[0]];
    let coeff=m.left;
    if(m.split){
      const [u,v,h]=m.split,z=a*v-b*u;
      if(a*u+b*v-h>sign*(.36*Math.abs(z-left)-.45*Math.abs(z-right)-.02))coeff=m.right;
    }
    return P.run([0,0,1],[{left:coeff}],[a,b]);
  }
  let max=0,tests=0,changed=0,prefix=0,offers=0,queries=0;
  function check(a,b){
    if(!(Math.abs(a-b)<1e-9))throw Error(i+' '+a+' '+b);
    max=Math.max(max,Math.abs(a-b));tests++;
  }
  for(const j of [0,1]){
    const part=newHost.channel(j),buy=part.budget();
    for(const [k,[x,y,z]] of env.practice[j].entries()){
      const t=[j,0,1],delta=expected(t,[x,y])-P.run(t,law,[x,y]);
      check(part.rows[k][2],z+delta);
      if(k>=96)check(buy([x,y]),z+delta);
    }
  }
  const u=P.rng(9600+39*i),trees=P.language([],4).graph,g=trees[Math.floor(u()*trees.length)];
  T.ar(11,()=>u());
  const factor=(u()<.5?1:-1)*(.7+.7*u());
  const all=w=>w.first.concat(w.replies,w.truth);
  for(const [b,w] of base.twins.entries()){
    const now=all(actual.twins[b]),prev=all(old.twins[b]),flat=all(w);
    base.public.X.concat(base.public.offers,w.query).forEach((v,k)=>{
      const x=w.lag.map((l,c)=>v[4*l+c]),diff=factor*(expected(g,x)-P.run(g,law,x));
      check(now[k],flat[k]+diff);
      check(prev[k]+now[k],2*flat[k]);
      if(Math.abs(diff)>1e-9){changed++;if(k<8)prefix++;else if(k<32)offers++;else queries++}
    });
  }
  return {i,tests,max,changed,prefix,offers,queries};
}
module.exports={test};
if(require.main===module)console.log(JSON.stringify(process.argv.slice(2).map(i=>test(+i))));
