'use strict';
// Follow a missed program through proposal, narrowing and export.
// Oracle structural identity and unused outcomes are diagnostics only.
const T=require('./temporal.cjs'),L=require('./reliable.cjs'),E=require('./clean_exam.cjs'),
 H=require('./curve_host.cjs'),A=require('./alternatives.cjs'),D=require('./moment_trial.cjs'),P=require('./prior.cjs'),
 w=require('./reliability_weights.json').learn.w,fs=require('node:fs');
const key=JSON.stringify,graphs=P.language([],4).graph;
const raw=fs.readFileSync(__dirname+'/clean_diagnose.jsonl','utf8').trim().split('\n').flatMap(JSON.parse);
function inspect(h,j){
  const t=raw.find(v=>v.i===h.i&&v.j===j);
  if(key(t.tree)===key(t.selected))return;
  const host=h.i%2?E.corner(h.i):H.teacher(h.i,'arc'),{public:p,twins}=host.scenario(),b=twins[j];
  const ops=L.parts(host).repair,u=L.build(ops,p),read=u.read(w,false,.45),v=h.out.learn[j];
  const X=p.X.concat(p.offers),Y=p.y.concat(b.replies),id=T.ar(8),a=key(t.tree);
  const proposal=q=>T.bind(graphs[q.j%576],T.ar(4,i=>Math.floor(q.j/576/(3**i))%3));
  const same=q=>key(q)===a;
  const steps=[];
  for(let k=0;k<=4;k++){
    const y=id.map(i=>Y[i]),x=id.map(i=>X[i]),d=u.propose(id,y,false,.45),s=read(id,y);
    const tree=A.choose(s.programs,x,y,p.offers).tree;
    const r=D.deploy({tree:t.tree,ops},x,y,X);
    const rmse=Math.sqrt(P.avg(id.map(i=>(Y[i]-r[i])**2)));
    steps.push({n:id.length,rmse,draws:d.filter(q=>same(proposal(q))).length,short:s.programs.filter(q=>same(q.tree)).length,chosen:same(tree)});
    if(k<4)id.push(v.trace[k][0]+8);
    else if(key(tree)!==key(t.selected))throw Error('export mismatch');
  }
  id.pop();
  const choices=[];
  for(let i=8;i<32;i++)if(!id.includes(i)){
    const z=id.concat(i),x=z.map(i=>X[i]),y=z.map(i=>Y[i]),s=read(z,y);
    const art=A.choose(s.programs,x,y,p.offers);
    const loss=P.avg(D.deploy(art,X,Y,b.query).map((v,j)=>(v-b.truth[j])**2));
    choices.push({id:i-8,exact:same(art.tree),loss});
  }
  return {i:t.i,j,loss:t.actual,steps,actual:v.trace[3][0],choices};
}
if(require.main===module)for(let i of process.argv.slice(2)){
  const h=require('./clean_check.cjs').read()[i];console.log(JSON.stringify([0,1].map(j=>inspect(h,j)).filter(Boolean)));
}
