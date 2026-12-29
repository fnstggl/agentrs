'use strict';
const P=require('./prior.cjs'),T=require('./temporal.cjs'),V=require('./reliability_check.cjs');
const {ar}=T,mean=P.avg;
function lag(t){
  const l=[];
  function walk(v){
    if(Number.isInteger(v))l.push(v);
    else{if(![0,1].includes(v[0])||v.length!==3)throw Error('operation');walk(v[1]);walk(v[2])}
  }
  walk(t);l.sort((x,y)=>x%4-y%4);
  if(l.length!==4||l.some((x,i)=>x%4!==i||x>11||x<0))throw Error('tree');
  return l.map(x=>Math.floor(x/4));
}
function compare(n,seed){
  const r=P.rng(seed);
  const draws=ar(10000,()=>ar(n,j=>2*Math.floor(r()*n/2)+(j%2)));
  return d=>{
    if(d.length!==n||!d.every(Number.isFinite))throw Error('data');
    const b=new Float64Array(draws.length);
    for(let i=0;i<b.length;i++){let s=0;for(let j=0;j<n;j++)s+=d[draws[i][j]];b[i]=s/n}
    b.sort();
    const q=p=>{const v=p*(b.length-1),i=Math.floor(v);return b[i]+(v-i)*(b[i+1]-b[i])};
    const lo=q(.025),hi=q(.975),arc=mean(d.filter((_,j)=>j%2===0)),corner=mean(d.filter((_,j)=>j%2)),omit=mean(d.slice().sort((a,b)=>a-b).slice(0,-1));
    return {mean:mean(d),lo,hi,arc,corner,omit,wins:d.filter(x=>x>1e-10).length,losses:d.filter(x=>x< -1e-10).length,passed:Math.min(lo,arc,corner,omit)>0};
  };
}
function audit(H){
  const methods=['original','ridge','ordinary','trim','wide','prior','early','reverse','learn'];
  const report={},pair=compare(64,105493),raw={};
  for(const h of H){
    if(Object.keys(h.out).length!==methods.length)throw Error('methods');
    for(const k of methods){
      const a=h.out[k];
      if(a.length!==2||a[0].trace[0].slice(0,3).join()!==a[1].trace[0].slice(0,3).join()||
        JSON.stringify(a[0].initial)!==JSON.stringify(a[1].initial))throw Error('prefix');
    }
  }
  for(const k of methods.concat(['fixed','replay','frozen','restart'])){
    const get=h=>h.out[k]||h.out.learn.map(x=>k==='fixed'?x.fixed:k==='frozen'?{tree:x.initial,loss:[x.frozen,null]}:
      k==='replay'?{tree:x.replay.tree,loss:[x.replay.now,x.replay.common]}:{tree:x.full.tree,loss:[null,x.full.common]});
    const records=H.flatMap(get);
    const loss=raw[k]=[0,1].map(j=>records[0].loss[j]===null?null:H.map(h=>mean(get(h).map(q=>q.loss[j]))));
    report[k]={start:records[0].start===undefined?null:mean(records.map(x=>x.start)),
      mean:loss.map(v=>v&&mean(v)),arc:loss.map(v=>v&&mean(v.filter((_,i)=>i%2===0))),
      corner:loss.map(v=>v&&mean(v.filter((_,i)=>i%2))),
      exact:records.filter((q,i)=>lag(q.tree).join()===H[i>>1].lag[i%2].join()).length,
      differentFromLearn:records.filter((q,i)=>JSON.stringify(q.tree)!==JSON.stringify(H[i>>1].out.learn[i%2].tree)).length};
  }
  function contrast(a,b){return raw[a].map((x,i)=>x&&raw[b][i]?pair(x.map((v,j)=>v-raw[b][i][j])):null)}
  const differences={};
  for(const a of Object.keys(report))if(a!=='learn')differences[a+' minus learn']=contrast(a,'learn');
  for(const [a,b] of [['ordinary','fixed'],['fixed','learn'],['original','ordinary'],['original','ridge'],['original','trim'],['ordinary','wide']])differences[a+' minus '+b]=contrast(a,b);
  const ok=k=>differences[k+' minus learn'].every(x=>x.passed);
  const promote=['original','ridge','ordinary','trim','wide','prior'].every(ok);
  return {report,differences,promote,experience:promote&&ok('early')&&ok('reverse'),ms:H.reduce((s,h)=>s+h.ms,0)};
}
module.exports={audit,lag,compare};
if(require.main===module)console.log(JSON.stringify(audit(V.read()),null,2));
