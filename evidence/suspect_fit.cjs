'use strict';
// Learn a distribution of plausible readouts from previously deployed
// computations and their subsequent observations, without grading queries.
const C=require('./clean_check.cjs'),H=require('./curve_host.cjs'),E=require('./clean_exam.cjs'),
 L=require('./reliable.cjs'),D=require('./moment_trial.cjs'),P=require('./prior.cjs');
function history(h){
  const host=h.i%2?E.corner(h.i):H.teacher(h.i,'arc'),{public:p,twins}=host.scenario();
  const parts=L.parts(host).repair,X=p.X.concat(p.offers);
  return h.out.ordinary.map(({tree},j)=>{
    function f(t,x){return typeof t==='number'?x[t]:D.evalNode(parts[t[0]],f(t[1],x),f(t[2],x))}
    const z=X.map(x=>f(tree,x)),y=p.y.concat(twins[j].replies),a=P.avg(z),b=P.avg(y);
    let v=.002,c=0;
    for(let i=0;i<32;i++){c+=(z[i]-a)*(y[i]-b);v+=(z[i]-a)**2}
    const slope=c/v,offset=b-slope*a;
    const err=y.map((q,k)=>Math.abs(q-offset-slope*z[k])/Math.max(.1,1-1/32-(z[k]-a)**2/v));
    return {i:h.i,j,s:Math.abs(slope),b:offset,err};
  });
}
function train(samples){
  function median(a){const x=a.slice().sort((a,b)=>a-b);return (x[x.length>>1]+x[(x.length-1)>>1])/2}
  function mad(a){const m=median(a);return 1.4826*median(a.map(x=>Math.abs(x-m)))}
  const s=samples.map(x=>x.s),b=samples.map(x=>x.b),e=samples.flatMap(x=>x.err);
  const sig=Math.max(.015,1.4826*median(e)),p=(1+e.filter(x=>x>6*sig).length)/(50+e.length);
  return {center:median(s),spread:Math.max(.08,mad(s)),offset:Math.max(.08,mad(b)),sigma:sig,rate:p};
}
module.exports={history,train};
if(require.main===module){
 const data=C.read();for(const i of process.argv.slice(2))console.log(JSON.stringify(history(data[+i])));
}
