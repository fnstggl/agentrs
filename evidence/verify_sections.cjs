'use strict';
// Recompute tree losses independently from the archived choices and check
// observation access by replacing and restoring the order of responses.
const fs=require('node:fs'),S=require('./sections.cjs'),T=require('./temporal.cjs'),P=require('./prior.cjs'),R=require('./revision.cjs');
function score(g,ops,X,y,w){
  const run=x=>P.run(g,ops,x),z=X.map(run),u=P.avg(z),v=P.avg(y);
  let top=0,bottom=.03;
  for(let j=0;j<z.length;j++){top+=(z[j]-u)*y[j];bottom+=(z[j]-u)**2}
  return P.avg(w.query.map((q,i)=>(v+(run(q)-u)*top/bottom-w.truth[i])**2));
}
function validate(h){
  const {arms}=S.histories(h.i),{public:p,twins}=T.host(h.i);
  let checks=0,max=0;
  const eq=(a,b)=>{
    if(!Number.isFinite(a-b)||Math.abs(a-b)>1e-9)throw Error('replay mismatch');
    max=Math.max(max,Math.abs(a-b));checks++;
  };
  for(const [k,ops] of Object.entries(arms)){
    for(const [b,w] of twins.entries()){
      const panel=h.out[k][b];
      const allX=p.X.concat(p.offers),allY=p.y.concat(w.replies);
      for(const mode of ['own','fixed']){
        const {tree,loss,trace}=panel[mode];
        for(const [j,,,y] of trace)eq(y,w.replies[j]);
        const ids=T.ar(8).concat(trace.map(r=>8+r[0]));
        eq(score(tree,ops,ids.map(j=>allX[j]),ids.map(j=>allY[j]),w),loss[0]);
        eq(score(tree,ops,allX,allY,w),loss[1]);
      }
    }
  }
  return {checks,max};
}
function challenge(){
  const a=R.histories(100223),first=a.env.practice[1].slice(0,96),p=R.surface(first).p;
  const play=(batch,flip)=>{
    const seq=[];
    S.learn(first,p,x=>{
      seq.push(x);
      const y=P.run([0,0,1],[a.env.law[1]],x);
      return flip&&seq.length===3?(P.run([0,0,1],[{left:p.left}],x)+P.run([0,0,1],[{left:p.right}],x)-y):y;
    },batch);
    return seq.map(x=>JSON.stringify(x));
  };
  const left=play(false,false),right=play(false,true);
  if(left.length!==32||left.findIndex((a,i)=>a!==right[i])!==3||
     left.join()!==play(false,false).join()||play(true,false).join()!==play(true,true).join())throw Error('uncontrolled intervention');
}
module.exports={score,validate,challenge};
if(require.main===module){
  challenge();
  const rows=T.ar(8,i=>fs.readFileSync(__dirname+'/sections_'+i+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
  if(rows.length!==96||rows.some((h,i)=>h.i!==101400+i))throw Error('coverage');
  const a=rows.map(validate);
  console.log({checks:a.reduce((s,r)=>s+r.checks,0),max:Math.max(...a.map(r=>r.max))});
}
