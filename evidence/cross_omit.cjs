'use strict';
// Complete the crossed deployment panel without another search.
const fs=require('node:fs'),H=require('./curve_host.cjs'),A=require('./alternatives.cjs'),
 R=require('./revision.cjs'),M=require('./moment.cjs'),B=require('./agreement.cjs'),P=require('./prior.cjs');
const rows=(name,j)=>fs.readFileSync(__dirname+'/'+name+'_'+j+'.jsonl','utf8').trim().split('\n').map(JSON.parse);
function cross(h,old){
  if(h.i!==old.i)throw Error('history');
  const host=H.teacher(h.i,old.shape),post=A.recover(host.channel(1)),{public:p,twins}=host.scenario();
  const hard=post.model,repair=post.C?B.refine(hard,post.rows,post.base):hard;
  const smooth=R.surface(host.channel(0).rows).p,X=p.X.concat(p.offers);
  return twins.map((w,b)=>{
    const ids=old.out.full[b].own.trace.map(t=>t[0]);
    function interpret(tree,op){
      const evalTree=(x,t)=>typeof t==='number'?x[t]:M.apply(t[0]===0?smooth:op,evalTree(x,t[1]),evalTree(x,t[2]));
      function loss(input,y){
        const a=input.map(x=>evalTree(x,tree)),u=P.avg(a),v=P.avg(y);
        let xy=0,xx=.03;
        for(let j=0;j<a.length;j++){xy+=(a[j]-u)*(y[j]-v);xx+=(a[j]-u)**2}
        return P.avg(w.query.map((x,j)=>(v+xy/xx*(evalTree(x,tree)-u)-w.truth[j])**2));
      }
      return [loss(p.X.concat(ids.map(t=>p.offers[t])),p.y.concat(ids.map(t=>w.replies[t]))),loss(X,p.y.concat(w.replies))];
    }
    const a=h.out.hard[b],r=h.out.repair[b];
    for(const [x,y] of [[interpret(a.tree,hard),a.loss],[interpret(a.tree,repair),r.frozen],[interpret(r.tree,repair),r.loss]]){
      if(x.some((t,j)=>!Number.isFinite(t)||Math.abs(t-y[j])>1e-9))throw Error('replay mismatch');
    }
    return interpret(r.tree,hard);
  });
}
for(let j=0;j<6;j++){
  const old=rows('alternatives',2*j).concat(rows('alternatives',2*j+1));
  rows('omit',j).forEach((h,b)=>console.log(JSON.stringify({i:h.i,loss:cross(h,old[b])})));
}
