'use strict';
// Independent of join.js logic, the compiler and the simulator. Recreate
// inputs from the symmetric sample protocol in portable.js. Read the
// learned graph as a pair of truth tables; validate direct counts, fits,
// interventions and scores. Aggregate diagnostics are unweighted.
function readout({source,deck,verify},records){
  function specification(seed,kind,x){
    if(kind==='keep')return x%2;
    if(kind==='relabel')return 1-x%2;
    const [p,q,r,t,u,v,w]=source(seed).sample(11,7,1);
    const [g,a,b,c,d,e,f]=[p,q,r,t,u,v,w].map(i=>Math.floor(x/(2**i))%2);
    const [i,j,k,l]=g?[x%2,a,c,f]:[d,e,b,f];
    if(kind==='dual')return Math.min(Math.max(i,j),Math.max(k,l));
    if(kind==='overlap')return Math.max(i*j,k*l);
    if(kind==='parity')return Math.max(Math.abs(i-j),Math.abs(k-l));
    verify(kind==='stagger');
    return g?Math.max(Math.max(i,j)*k,l):Math.max(i*j,k)*l;
  }
  const domain=Array.from({length:4096},(_,i)=>i);
  const fold=(arr,f)=>arr.reduce((n,i)=>n+f(i),0);
  const roll={};
  for(const r of records){
    const {kind,seed,Y,events,arms}=r;
    verify(Y.length===32&&events.length===8);
    const seq=deck(seed+533000,8);
    events.forEach((e,i)=>{
      verify(e.choice>=0 && e.choice<24);
      seq.push(deck(seed+589000+107*i,24)[e.choice]);
      const freq=new Map();
      for(const v of e.predictions)freq.set(v,(freq.get(v)||0)+1);
      verify(e.predictions.length===Math.min(e.size,256));
      verify(e.predictions.length**2-fold([...freq.values()],v=>v*v)===e.best);
      if(e.size<=256)verify((freq.get(Y[i+8])||0)===e.after);
      if(i>0)verify(e.size===events[i-1].after);
    });
    seq.push(...deck(seed+623000,16));
    const truth=domain.map(x=>specification(seed,kind,x));
    verify(seq.every((s,i)=>s.length===31&&new Set(s).size===31&&fold(s,x=>truth[x])===Y[i]));
    const used=new Set(seq.flat()),test=domain.filter(i=>!used.has(i));
    verify(test.length===r.test);
    const scores=roll[kind]??={N:0,changed:0,active:0,covered:0,meanSurvivors:0,identicalSpace:0,identical16:0};
    scores.N++;
    scores.changed+=events.filter(e=>e.choice!==0).length;
    scores.active+=events.filter(e=>e.best>0).length;
    scores.covered+=Number(events[7].after>0);
    scores.meanSurvivors+=r.initial;
    scores.identicalSpace+=Number(r.sameSpace);
    scores.identical16+=Number(r.cold[0].same);
    verify(JSON.stringify(arms['16'].live.m)===JSON.stringify(arms['32'].live.m));
    for(let n of [16,32]) {
      const stage=scores[n]??={};
      for(let [name,obj] of Object.entries(arms[n])){
        const raw=domain.map(x=>{
          let key=name==='cut'||(x&(1<<obj.m[0]))===0?1:3;
          let id=0;
          for(let i=obj.m[key].length-1;i>=0;i--)id=2*id+Number((x&(1<<obj.m[key][i]))!==0);
          return Number((obj.m[key+1]&(1<<id))!==0);
        });
        const fn=(i,h)=>h>>raw[i]&1;
        const error=h=>seq.slice(0,n).reduce((v,s,i)=>v+(Y[i]-fold(s,x=>fn(x,h)))**2,0);
        const loss=Math.min(...[0,1,2,3].map(error));
        verify(loss===obj.loss&&loss===error(obj.head));
        const match=x=>Number(fn(x,obj.head)===truth[x]);
        verify(fold(test,match)===obj.test && fold(domain,match)===obj.all);
        const t=stage[name]??={held:0,exact:0,totalErrors:0};
        t.held+=obj.test/test.length;
        t.exact+=Number(obj.all===4096);
        t.totalErrors+=4096-obj.all;
      }
    }
  }
  for(const info of Object.values(roll)){
    for(let n of [16,32])for(let v of Object.values(info[n]))v.held/=info.N;
    info.meanSurvivors/=info.N;
  }
  return roll;
}
if(typeof module!=='undefined'){
  module.exports=readout;
  if(require.main===module) {
    const records=Array.from({length:8},(_,i)=>require('./fresh/'+(92210+i)+'.json')).flat();
    console.log(JSON.stringify(readout(require('./portable.js'),records),null,1));
  }
}
