'use strict';
// Host for the changed-component challenge. Replay exactly the same
// histories, inputs, time indices, affine readouts and additive noise under
// a different gate. The investigator never receives this truth function.
const R=require('./revision.cjs'),T=require('./temporal.cjs'),S=require('./sections.cjs'),P=require('./prior.cjs');
const {ar}=T;
function teacher(i,shape){
  const a=R.histories(i),{law,practice}=a.env;
  const r=P.rng(7013190+i*77),amp=(.16+.12*r())*(r()<.5?1:-1);
  const phi=2*Math.PI*r();
  const offset=z=>shape==='linear'?0:shape==='arc'?amp*(z*z-1/3):amp*Math.sin(3.5*z+phi);
  function truth(tree,x){
    if(typeof tree==='number')return x[tree];
    const l=truth(tree[1],x),b=truth(tree[2],x),p=law[tree[0]];
    if(!p.split)return P.run([0,0,1],[p],[l,b]);
    const [v,w,h]=p.split;
    return P.run([0,0,1],[{...p,split:[v,w,h+offset(w*l-v*b)]}],[l,b]);
  }
  function channel(j){
    const noise=practice[j].map(([x,y,z])=>z-P.run([j,0,1],law,[x,y]));
    const query=([x,y])=>truth([j,0,1],[x,y]);
    const rows=practice[j].map(([x,y],k)=>[x,y,query([x,y])+noise[k]]);
    function budget(){
      let n=96;
      return x=>{
        if(n>=128||x.some(v=>Math.abs(v)>1))throw Error('budget');
        return query(x)+noise[n++];
      };
    }
    return {rows,budget,query};
  }
  function scenario(){
    const {public:p,twins}=T.host(i),u=P.rng(9600+39*i);
    const graph=P.language(a.ops,4).graph,g=graph[Math.floor(u()*graph.length)];
    for(let k=0;k<11;k++)u(); // four lags, permutation, four twin lags
    const gain=(u()<.5?1:-1)*(.7+.7*u());
    const shifted=twins.map(w=>{
      const X=p.X.concat(p.offers,w.query),Y=p.y.concat(w.replies,w.truth);
      const out=X.map((x,j)=>{
        const v=w.lag.map((l,k)=>x[4*l+k]);
        return Y[j]+gain*(truth(g,v)-P.run(g,law,v));
      });
      return {lag:w.lag,first:out.slice(0,8),replies:out.slice(8,32),query:w.query,truth:out.slice(32)};
    });
    if(shifted[0].first.some((v,j)=>v!==shifted[1].first[j]))throw Error('prefix');
    return {public:{...p,y:shifted[0].first},twins:shifted};
  }
  return {channel,scenario};
}
function diagnostic(i){
  const r=P.rng(14700+i*171),test=ar(1024,()=>ar(2,()=>2*r()-1));
  const out={i};
  for(const shape of ['linear','arc','wave']){
    const {rows,budget,query}=teacher(i,shape).channel(1);
    const first=rows.slice(0,96),p=R.surface(first).p,uniform=R.surface(rows).p;
    const pick=b=>p.split?S.learn(first,p,budget(),b).model:uniform;
    const models={uniform,adaptive:pick(false),batch:pick(true)};
    out[shape]=Object.fromEntries(Object.entries(models).map(([k,m])=>[k,P.avg(test.map(x=>(P.run([0,0,1],[m],x)-query(x))**2))]));
  }
  return out;
}
module.exports={teacher,diagnostic};
if(require.main===module)for(const i of process.argv.slice(2))console.log(JSON.stringify(diagnostic(+i)));
