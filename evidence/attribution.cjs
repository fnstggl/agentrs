'use strict';
// Diagnostic only. Uses simulator answers after estimation to identify which
// branch generated each observation. Never imported by the research policy.
const A=require('./alternatives.cjs'),B=require('./agreement.cjs'),P=require('./prior.cjs'),
  M=require('./moment.cjs'),R=require('./revision.cjs'),H=require('./curve_host.cjs');
function inspect(i){
  const host=H.teacher(i,i%2?'wave':'arc'),channel=host.channel(1);
  const p=A.recover(channel);
  if(!p.C)return {i,split:false};
  const q=B.refine(p.model,p.rows,p.base);
  const [u,v,h]=q.split,actual=R.histories(i).env.law[1];
  // Align left/right by direction, without choosing the better score.
  const cosine=u*actual.split[0]+v*actual.split[1];
  const probe=p.rows.map(([x,y,z])=>{
    const a=M.apply({left:actual.left},x,y),b=M.apply({left:actual.right},x,y);
    const clean=channel.query([x,y]);
    if(clean!==a&&clean!==b)throw Error('invalid source');
    const right=(clean===b)!==(cosine<0);
    const d=u*x+v*y-h-M.phi(v*x-u*y).reduce((s,a,j)=>s+a*q.m[j],0);
    const e=t=>(M.apply({left:t},x,y)-z)**2;
    const zeta=d/.021+(e(q.left)-e(q.right))/(2*.035**2);
    return [Number((d>0)!==right),Number((zeta>0)!==right),1/(1+Math.exp(right?zeta:-zeta))];
  });
  function tally(rows){return [0,1,2].map(j=>rows.reduce((s,v)=>s+v[j],0))}
  return {i,split:true,cosine,first:tally(probe.slice(0,96)),active:tally(probe.slice(96))};
}
for(let i=104200;i<104296;i++)console.log(JSON.stringify(inspect(i)));
