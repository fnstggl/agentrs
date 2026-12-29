"use strict";
const P=require('./prior.cjs');
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i));
const sum=a=>a.reduce((v,x)=>v+x,0);
// Screen structures by ordinary evidence and a separate single-deletion
// bound. All labels return for final scoring and fresh fits.
function screen(D,Z,y){
  const n=y.length,t=sum(y),yy=sum(y.map(v=>v*v));
  const ordinary=new Float64Array(D.G).fill(Infinity), robust=ordinary.slice();
  for(let j=0;j<D.N;j++){
    let a=0,b=0,c=0;
    for(let k=0;k<n;k++){
      const z=Z[k][j]; a+=z; b+=z*z; c+=z*y[k];
    }
    const den=b-a*a/n+.03,slope=(c-a*t/n)/den;
    const loss=yy-t*t/n-slope*(c-a*t/n);
    let best=loss;
    for(let k=0;k<n;k++){
      const u=Z[k][j]-a/n, v=y[k]-t/n-slope*u;
      best=Math.min(best,loss-v*v/(1-1/n-u*u/den));
    }
    const g=j%D.G;
    ordinary[g]=Math.min(ordinary[g],loss);
    robust[g]=Math.min(robust[g],best);
  }
  const rank=v=>seq(D.G).sort((a,b)=>v[a]-v[b]);
  const A=rank(ordinary),B=rank(robust);
  return {top:A.slice(0,16),mixed:[...new Set([...A.slice(0,8),...B])].slice(0,16)};
}
function grid(D,prior,fine){
  const bank=[],mass=[];
  // Stratified cell subdivision vs a global shifted six by six lattice.
  const counts=seq(81,()=>1);
  if(!fine){
    bank.push(...D.bank); mass.push(...seq(81));
    for(let j=0;j<36;j++){
      const x=(Math.floor(j/6)-2.5)*1.5, y=(j%6-2.5)*1.5;
      const z=9*(4+Math.round(x))+4+Math.round(y);
      bank.push(P.move(D.bank[40],x*.11,y*.11)); mass.push(z); counts[z]++;
    }
  }else{
    for(let j=0;j<81;j++)for(let l=0;l<16;l++){
      bank.push(P.move(D.bank[j],(Math.floor(l/4)-1.5)*.0275,(l%4-1.5)*.0275));mass.push(j);
    }
  }
  return {bank,p:Float64Array.from(mass,j=>prior[j]/(fine?16:counts[j]))};
}
function select(D,prior,X,y){
  const Z=P.compile(D,X),{mixed,top}=screen(D,Z,y);
  const coarse=P.exportSet(D,P.fit(D,Z,y,prior));
  const refine=(ids)=>{
    const {bank,p}=grid(D,prior,true);
    const m={bank,graph:ids.map(i=>D.graph[i]),G:ids.length,H:bank.length,N:ids.length*bank.length};
    return P.exportSet(m,P.fit(m,P.compile(m,X),y,p));
  };
  const {bank,p}=grid(D,prior,false);
  const ext={...D,bank,H:bank.length,N:bank.length*D.G};
  const tail={...D,bank:bank.slice(81),H:36,N:36*D.G};
  const full=Z.map((row,i)=>{
    const z=new Float64Array(ext.N);z.set(row);z.set(P.compile(tail,[X[i]])[0],D.N);return z;
  });
  return {coarse,global:P.exportSet(ext,P.fit(ext,full,y,p)),
    live:refine(mixed),standard:refine(top),mixed,top};
}
function measure(D,prior,X,y,h){
  const t=Date.now(),{mixed,top,...all}=select(D,prior,X,y);
  const loss={},trees={};
  for(const [k,a] of Object.entries(all)){
    loss[k]=P.score(a,X,y,h);
    trees[k]=a.map(e=>D.graph.indexOf(e.tree));
  }
  return {loss,trees,mixed,top,ms:Date.now()-t};
}
function priorState(i,log){
  const {L,D,tasks,tests}=P.scenario(i);
  let p=P.uniform(81);
  const trace=[];
  for(let j=0;j<4;j++){
    const h=tasks[j];
    const a=P.episode(L,p,h.start,h.open(),951312+17*i+j,'isolate',log&&log[j].map(t=>t.x));
    trace.push(a.trace);
    p=a.posterior;
  }
  return {D,tests,p:P.mix(p,.15),trace};
}
function recipients(i,archive=null,only=null){
  const t=Date.now(),{D,tests,p,trace}=priorState(i,archive?.practice);
  const rows=[];
  for(let j=0;j<3;j++){
    if(only!==null&&only!==j)continue;
    const h=tests[j],a=P.episode(D,p,h.start,h.open(),5111132+i*17+j,'spread',archive?.rows[j].trace.map(t=>t.x));
    const X=a.X.concat(h.more),y=a.y.concat(h.extra);
    const scores=[12,32].map(n=>measure(D,p,X.slice(0,n),y.slice(0,n),h));
    if(archive)for(let k=0;k<2;k++)if(Math.abs(scores[k].loss.coarse-archive.rows[j].loss.live[4+k])>1e-9)throw Error('replay');
    rows.push({j,trace:a.trace,scores});
  }
  return {i,trace,rows,ms:Date.now()-t};
}
module.exports={screen,grid,select,measure,priorState,recipients};
if(require.main===module){
  for(const id of process.argv.slice(2)){
    if(id==='pilot'){
      const archive=Array.from({length:6},(_,j)=>require('node:fs').readFileSync(__dirname+'/prior_'+j+'.jsonl','utf8').trim().split('\n').map(JSON.parse)).flat();
      for(const [i,j] of [[90204,0],[90215,0],[90218,2],[90213,2]]){
        const h=recipients(i,archive[i-90200],j);
        console.log(JSON.stringify(h.rows[0].scores.map(v=>v.loss)));
      }
    }else console.log(JSON.stringify(recipients(+id)));
  }
}
