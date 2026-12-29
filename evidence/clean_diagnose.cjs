'use strict';
// Privileged post-test interventions. Never an input to the learner.
const T=require('./temporal.cjs'),L=require('./reliable.cjs'),E=require('./clean_exam.cjs'),
  H=require('./curve_host.cjs'),W=require('./tied.cjs'),P=require('./prior.cjs'),D=require('./moment_trial.cjs');
function explain(h){
  const i=h.i,host=i%2?E.corner(i):H.teacher(i,'arc');
  const {public:p,twins}=host.scenario(),ops=L.parts(host).repair,law=W.world(i).law;
  const r=P.rng(9600+39*i),g=P.language([],4).graph[Math.floor(r()*576)];
  const k=P.rng(477619+71*i),a=-.65+.48*k(),b=.17+.48*k(),d=k()<.5?-1:1;
  const s=P.rng(7013190+i*77),amp=(.16+.12*s())*(s()<.5?1:-1);
  const shift=z=>i%2?d*(.36*Math.abs(z-a)-.45*Math.abs(z-b)-.02):amp*(z*z-1/3);
  function exec(t,x,mode){
    if(typeof t==='number')return x[t];
    const l=exec(t[1],x,mode),m=exec(t[2],x,mode),j=t[0],q=law[j],w=ops[j];
    if(mode==='fit')return D.evalNode(w,l,m);
    if(mode==='exact')return j===0?D.evalNode(q,l,m):node(q,q,l,m);
    if(!j||!w.split)return D.evalNode(w,l,m);
    // Map left and right if the two separating normals point in opposite directions.
    const flip=w.split[0]*q.split[0]+w.split[1]*q.split[1]<0;
    const coeff=c=>flip?{left:c.right,right:c.left}:{left:c.left,right:c.right};
    if(mode==='gate')return node(q,coeff(w),l,m);
    if(mode==='coeff')return D.evalNode({...w,...coeff(q)},l,m);
    throw Error(mode);
  }
  function node(q,c,x,y){
    const [u,v,b]=q.split;
    return D.evalNode({...c,split:[u,v,b+shift(v*x-u*y)],m:null},x,y);
  }
  return twins.map((w,j)=>{
    const v=h.out.learn[j],tree=T.bind(g,w.lag),all=p.X.concat(p.offers),answers=p.y.concat(w.replies);
    function score(t,mode){
      const f=x=>exec(t,x,mode),u=all.map(f),a=P.avg(u),b=P.avg(answers);
      const slope=P.avg(u.map((z,k)=>(z-a)*(answers[k]-b)))/(P.avg(u.map(z=>(z-a)**2))+.03/u.length);
      return P.avg(w.query.map((x,k)=>(b+slope*(f(x)-a)-w.truth[k])**2));
    }
    if(Math.abs(score(v.tree,'fit')-v.loss[1])>1e-9)throw Error('replay');
    return {i,j,tree,selected:v.tree,split:!!ops[1].split,actual:v.loss[1],perfectParts:score(v.tree,'exact'),
      correctGraph:score(tree,'fit'),correctGraphAndGate:score(tree,'gate'),correctGraphAndCoeffs:score(tree,'coeff'),both:score(tree,'exact')};
  });
}
module.exports={explain};
if(require.main===module)for(const a of process.argv.slice(2))for(const h of require('./clean_check.cjs').read().slice(+a,+a+8))console.log(JSON.stringify(explain(h)));
