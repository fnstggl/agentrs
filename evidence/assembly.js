"use strict";
// Shared learned nonlinear instruction. Unknown input bindings are latent.
// No operation targets, true graphs or gains are passed to fit() or investigate().
function rng(seed) {
  let x=seed>>>0;
  return ()=>{ x=(x+0x6D2B79F5)|0; let t=Math.imul(x^(x>>>15),1|x);
    t=(t+Math.imul(t^(t>>>7),61|t))^t; return ((t^(t>>>14))>>>0)/4294967296; };
}
const vec=n=>new Float64Array(n);
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const check=(ok,msg)=>{if(!ok) throw Error(msg);};
function init(seed) {
  const r=rng(seed);
  return Float64Array.from({length:8},()=>1.2*r()-.6);
}
function cell(w,a,b) {
  return Math.tanh(w[0]+a*w[1]+b*w[2]+a*b*w[3]+a*a*(w[4]+b*w[6])+b*b*(w[5]+a*w[7]));
}
function grammar(d,max) {
  const out=[];
  function extend(g) {
    if(g.length>=2) out.push(g);
    if(g.length===max) return;
    for(let j=0;j<d;j++) if(!g.includes(j)) extend([...g,j]);
  }
  extend([]);
  return out;
}
function value(w,g,x,inner=w) {
  let a=x[g[0]];
  for(let i=1;i<g.length;i++) a=cell(i===g.length-1?w:inner,a,x[g[i]]);
  return a;
}
// s = n, sum z, sum y, sum zz, sum zy, sum yy
function add(s,z,y) {
  s[0]++; s[1]+=z; s[2]+=y; s[3]+=z*z; s[4]+=z*y; s[5]+=y*y;
}
function solve(s) {
  const [n,z,y,zz,zy,yy]=s;
  const v=zz-z*z/n, c=zy-z*y/n, a=c/(v+.0001);
  return [a,(y-a*z)/n,Math.max(0,yy-y*y/n-a*c),v];
}
function scores(loss,t) {
  const m=Math.min(...loss);
  const w=loss.map(x=>Math.exp((m-x)/t));
  const sum=w.reduce((a,b)=>a+b);
  return w.map(x=>x/sum);
}
function grad(w,rows,G,temp) {
  const n=rows.length, scratch=vec(n*G.length), fits=[], res=[];
  for(let j=0;j<G.length;j++) {
    const s=vec(6);
    for(let i=0;i<n;i++) {
      const {x,y}=rows[i], z=value(w,G[j],x);
      scratch[j*n+i]=z; add(s,z,y);
    }
    const f=solve(s);
    fits.push(f); res.push(f[2]/n);
  }
  const p=scores(res,temp), dw=vec(w.length), acts=vec(8);
  // Envelope gradient of the regularized profile residual for each graph.
  for(let j=0;j<G.length;j++) if(p[j]>1e-12) {
    const [s,bias]=fits[j], g=G[j];
    for(let i=0;i<n;i++) {
      const {x,y}=rows[i], z=scratch[j*n+i];
      let delta=2*s*p[j]*(s*z+bias-y)/n;
      acts[0]=x[g[0]];
      for(let k=1;k<g.length;k++) acts[k]=cell(w,acts[k-1],x[g[k]]);
      for(let k=g.length-1;k>0;k--) {
        const a=acts[k-1], b=x[g[k]];
        delta*=1-acts[k]*acts[k];
        dw[0]+=delta; dw[1]+=delta*a; dw[2]+=delta*b; dw[3]+=delta*a*b;
        dw[4]+=delta*a*a; dw[5]+=delta*b*b; dw[6]+=delta*a*a*b; dw[7]+=delta*a*b*b;
        delta*=w[1]+b*w[3]+2*a*(w[4]+b*w[6])+b*b*w[7];
      }
    }
  }
  const m=Math.min(...res);
  return {dw,loss:m-temp*Math.log(res.reduce((s,x)=>s+Math.exp((m-x)/temp),0))};
}
function fit(w0,tasks,steps,seed,max=3,lr=.028) {
  const w=w0.slice(), m=vec(8), v=vec(8), r=rng(seed), G=grammar(tasks[0][0].x.length,max);
  for(let t=1;t<=steps;t++) {
    const D=tasks[Math.floor(r()*tasks.length)], {dw}=grad(w,D,G,.018*Math.pow(.08,t/steps));
    for(let j=0;j<w.length;j++) {
      m[j]=.9*m[j]+.1*dw[j]; v[j]=.999*v[j]+.001*dw[j]**2;
      w[j]-=lr*(1-.8*t/steps)*(m[j]/(1-.9**t))/(Math.sqrt(v[j]/(1-.999**t))+1e-8);
    }
  }
  return w;
}

function variants(w) {
  const swap=[0,2,1,3,5,4,7,6];
  return [w,w.map((x,i)=>w[swap[i]])].flatMap(v=>[v,v.map(x=>-x)]);
}
function refit(w,g,D,inner=w) {
  const s=vec(6);
  for(const {x,y} of D) add(s,value(w,g,x,inner),y);
  return solve(s);
}
function supportLoss(w,tasks,G) {
  return mean(tasks.map(D=>{
    let l=Infinity;
    for(const g of G) l=Math.min(l,refit(w,g,D)[2]);
    return l/D.length;
  }));
}
// The simple tasks constrain the function only up to sign and input order.
// Resolve ambiguity on the whole collection without any graph annotations.
function unfold(tasks,seed,steps=130,starts=4,start=null) {
  const d=tasks[0][0].x.length, G=grammar(d,3);
  const pool=[];
  for(let i=0;i<starts;i++) {
    const w=fit(i===0&&start?start:init(seed+i),tasks,steps,seed+i,2,.045);
    pool.push(...variants(w));
  }
  const rank=pool.map(w=>({w,L:supportLoss(w,tasks,G)})).sort((a,b)=>a.L-b.L);
  const final=rank.slice(0,2).map(({w})=>fit(w,tasks,steps,seed+100,3,.027));
  return final.map(w=>({w,L:supportLoss(w,tasks,G)})).sort((a,b)=>a.L-b.L)[0];
}

// Host side only. Laws and correct bindings never enter the learner.
function problem(seed,d,k,law,n=32) {
  const r=rng(seed), cols=Array.from({length:d},(_,i)=>i);
  const role=Array.from({length:k},()=>cols.splice(Math.floor(r()*cols.length),1)[0]);
  const gain=(r()<.5?-1:1)*(.7+.7*r()), offset=r()-.5;
  const row=()=>{
    const x=Float64Array.from({length:d},()=>2*r()-1);
    let a=x[role[0]];
    for(let i=1;i<k;i++) a=law(a,x[role[i]],i);
    const y=offset+gain*a+.03*Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
    return {x,y};
  };
  const first=Array.from({length:n},row), pool=Array.from({length:48},row), query=Array.from({length:96},row);
  return {first,pool,query,role};
}
const law0=(a,b)=>Math.tanh(1.45*a-.9*b+1.3*a*b+.22);
const law1=(a,b)=>Math.sin(1.55*a+.85*b-.8*a*b-.42);
const law2=(a,b)=>Math.tanh(-.6*a+1.4*b-1.6*a*b-.75*b*b+.12);
function history(seed,law,n=64) {
  return Array.from({length:n},(_,i)=>problem(seed+i,4,2+(i%2),law).first);
}
function study(seed,law,steps=280,n=64) {
  const ts=history(seed,law,n);
  const start=fit(init(seed),ts.slice(0,4),steps,seed+70);
  const replay=fit(start,ts.slice(0,4),steps,seed+71);
  const more=fit(start,ts,steps,seed+71);
  return {start,replay,more};
}

function exportGraph(w,g,D,inner=w) {
  const graph=g.slice(), weights=w.slice(), recurse=inner.slice();
  const [s,b]=refit(weights,graph,D,recurse);
  return {graph, weights, recurse, s,b};
}
function deploy(art,x) {
  return art.b+art.s*value(art.weights,art.graph,x,art.recurse);
}
function host(task) {
  const sold=new Set(), trace=[];
  return {first:task.first.slice(),offers:task.pool.map(z=>z.x),trace,
    buy(i,forecast,graph) {
      check(!sold.has(i)&&Number.isFinite(forecast)&&sold.size<24,"invalid purchase");
      sold.add(i);
      trace.push({i,forecast,graph:graph.slice()});
      return task.pool[i].y;
    }};
}
const stops=[8,12,16,24,32];
function investigate(w,H,mode="active",limit=4,forced=null) {
  const D=H.first.slice(), G=grammar(D[0].x.length,limit);
  const all=[...D.map(z=>z.x),...H.offers];
  const Z=G.map(g=>Float64Array.from(all,x=>value(w,g,x)));
  const sums=Z.map(z=>{
    const s=vec(6); D.forEach(({y},i)=>add(s,z[i],y)); return s;
  });
  const free=new Set(H.offers.keys()), path=[], errors=[];
  let evals=0;
  for(let t=0;t<=24;t++) {
    const fits=sums.map(s=>solve(s));
    const loss=fits.map(f=>f[2]);
    const best=loss.indexOf(Math.min(...loss)), g=G[best];
    const p=scores(loss,Math.max(.006,1.8*loss[best]/(D.length-2)));
    evals+=fits.length;
    if(stops.includes(D.length)) {
      const art=exportGraph(w,g,D);
      check(Math.abs(art.s-fits[best][0])<1e-7,"refit mismatch");
      path.push({art,D:D.slice(),pre:errors.slice(),sse:loss[best],evals});
    }
    if(t===24) break;
    let pick=t, top=-1;
    if(forced) pick=forced[t];
    else if(mode!=="passive") {
      for(const i of free) {
        let a=0,b=0;
        for(let j=0;j<G.length;j++) {
          const v=fits[j][0]*Z[j][8+i]+fits[j][1];
          a+=p[j]*v; b+=p[j]*v*v;
        }
        let score=b-a*a;
        if(mode==="coverage") {
          score=Infinity;
          for(const {x} of D) score=Math.min(score,dist(x,H.offers[i]));
        }
        if(score>top) {top=score;pick=i;}
      }
    }
    free.delete(pick);
    const pred=fits[best][0]*Z[best][8+pick]+fits[best][1];
    const y=H.buy(pick,pred,g);
    errors.push((y-pred)**2);
    D.push({x:H.offers[pick],y});
    sums.forEach((s,j)=>add(s,Z[j][8+pick],y));
  }
  return {path,trace:H.trace,evals};
}
function dist(x,y) {
  let d=0;
  for(let i=0;i<x.length;i++) d+=(x[i]-y[i])**2;
  return d;
}
function error(f,query) {
  let loss=0;
  for(const {x,y} of query) loss+=(y-f(x))**2;
  return loss/query.length;
}
function curve(w,task,mode="active",limit=4,forced=null) {
  const a=investigate(w,host(task),mode,limit,forced);
  return a.path.map(({art})=>error(x=>deploy(art,x),task.query));
}

// Conventional control. Select a kernel and ridge strength on purchased rows
// by exact leave-one-out residuals. Include the constant in each kernel.
function kernel(x,y,k) {
  if(k>=2) return 1+Math.exp(-dist(x,y)/[0,0,1,3,8][k]);
  let dot=0;
  for(let i=0;i<x.length;i++) dot+=x[i]*y[i];
  return (1+dot/x.length)**(k+1);
}
function ridge(D) {
  const n=D.length;
  let best=Infinity,predict;
  for(let k=0;k<5;k++) for(const reg of [.003,.06,.5]) {
    const L=D.map(()=>vec(n)), A=D.map(()=>vec(n));
    for(let i=0;i<n;i++) {
      for(let j=0;j<=i;j++) {
        let b=kernel(D[i].x,D[j].x,k)+(i===j?reg:0);
        for(let l=0;l<j;l++) b-=L[i][l]*L[j][l];
        L[i][j]=i===j?Math.sqrt(b):b/L[j][j];
      }
      for(let j=0;j<=i;j++) {
        let b=+(i===j);
        for(let l=j;l<i;l++) b-=L[i][l]*A[l][j];
        A[i][j]=b/L[i][i];
      }
    }
    const u=vec(n),a=vec(n);
    for(let i=0;i<n;i++) for(let j=0;j<=i;j++) u[i]+=A[i][j]*D[j].y;
    let cv=0;
    for(let i=0;i<n;i++) {
      let d=0;
      for(let j=i;j<n;j++) {d+=A[j][i]**2; a[i]+=A[j][i]*u[j];}
      cv+=(a[i]/d)**2;
    }
    if(cv<best) {
      best=cv;
      predict=x=>{
        let out=0;
        for(let i=0;i<n;i++) out+=a[i]*kernel(D[i].x,x,k);
        return out;
      };
    }
  }
  return {predict,cv:best/n};
}
// Same 16 task positions for both histories. Random draws, restarts and
// gradient updates are paired. Each odd/even position retains its length.
function train(seed,law,steps=130) {
  const tasks=history(seed,law,16);
  const w=fit(init(seed+21),tasks.slice(0,4),steps,seed+101);
  const base=tasks.map((_,i)=>tasks[i%4]);
  const replay=unfold(base,seed+40,steps,4,w).w;
  const more=unfold(tasks,seed+40,steps,4,w).w;
  const flat=flatFit(tasks,seed+40,steps,w);
  return {w,replay,more,flat};
}
function flatFit(tasks,seed,steps,w) {
  const G=grammar(tasks[0][0].x.length,3);
  return [w,init(seed+1),init(seed+2),init(seed+3)]
    .map((v,i)=>fit(v,tasks,steps,seed+i,3,.035))
    .map(v=>({v,l:supportLoss(v,tasks,G)})).sort((a,b)=>a.l-b.l)[0].v;
}
function gradientCheck() {
  const w=init(120), G=grammar(4,3), D=history(707,law1,2)[1], t=.05;
  const {dw}=grad(w,D,G,t);
  for(let i=0;i<w.length;i++) {
    const a=w.slice(),b=w.slice();
    a[i]+=1e-5;b[i]-=1e-5;
    const num=(grad(a,D,G,t).loss-grad(b,D,G,t).loss)/2e-5;
    check(Math.abs(num-dw[i])<1e-5,"wrong derivative");
  }
}

const laws=[law0,law1,law2];
const foreign=(a,b)=>Math.cos(2.4*a+1.75*b-.6);
function panel(seed,idx,count=8) {
  const start=Date.now(), law=laws[idx];
  const {w,replay,more,flat}=train(seed,law);
  const trained=Date.now(), rows=[], stages={};
  let example;
  function timed(k,fn) {
    const t=Date.now(),out=fn();
    stages[k]=(stages[k]||0)+Date.now()-t;
    return out;
  }
  for(let i=0;i<count+count/2;i++) {
    const scenario=i<count?"deeper":"changed";
    const task=problem(seed+200+i,6,4,scenario==="deeper"?law:foreign,8);
    const run=timed("new",()=>investigate(more,host(task)));
    const labels=run.trace.map(o=>o.i);
    const y=task.query, loss=art=>error(x=>deploy(art,x),y);
    const own=run.path.map(({art})=>loss(art));
    const c=(k,v,mode="active",depth=4,order=null)=>timed(k,()=>curve(v,task,mode,depth,order));
    const pred={new:own,replay:c("replay",replay),flat:c("flat",flat),passive:c("passive",more,"passive"),
      sameRowsReplay:c("sameRowsReplay",replay,"active",4,labels),short:c("short",more,"active",3,labels),
      frozen:c("frozen",w,"active",4,labels)};
    const ridgeFits=timed("ridge",()=>run.path.map(({D})=>ridge(D)));
    pred.ridge=run.path.map((z,j)=>error(ridgeFits[j].predict,y));
    pred.cut=run.path.map(({art,D})=>loss(exportGraph(more,art.graph,D,init(seed+99))));
    pred.locked=run.path.map(({D})=>loss(exportGraph(more,run.path[0].art.graph,D)));
    pred.boundary=run.path.map(({D,pre,art},j)=>{
      if(pre.length<8) return own[j];
      // Predictive errors since the initial eight vs a fallback fit on earlier rows.
      const alt=ridgeFits[0].predict;
      const tail=D.slice(8);
      return mean(pre)>error(alt,tail)?pred.ridge[j]:own[j];
    });
    const old=run.path[0].art, end=run.path.at(-1), correct=g=>g.join()===task.role.join();
    const restored=exportGraph(more,end.art.graph,end.D,more);
    check(loss(restored)===own.at(-1),"restore");
    if(!i) example={trace:run.trace,first:old.graph,last:restored.graph,truth:task.role};
    rows.push({scenario,i,first:correct(old.graph),last:correct(restored.graph),revised:old.graph.join()!==restored.graph.join(),
      pred:Object.fromEntries(Object.entries(pred).map(([k,v])=>[k,v.map(x=>+x.toFixed(7))]))});
  }
  return {seed,idx,steps:130,trainMs:trained-start,wallMs:Date.now()-start,stages,rows,example};
}
function aggregate(R,scenario) {
  const ks=Object.keys(R[0].rows[0].pred);
  const block=R.map(b=>b.rows.filter(x=>x.scenario===scenario));
  const C=(rows,k)=>stops.map((_,i)=>mean(rows.map(z=>z.pred[k][i])));
  const L=Object.fromEntries(ks.map(k=>[k,stops.map((_,i)=>mean(block.map(b=>C(b,k)[i])))]));
  const byBlock=block.map(b=>Object.fromEntries(ks.map(k=>[k,C(b,k).at(-1)])));
  const share=k=>mean(block.map(b=>mean(b.map(z=>+z[k]))));
  return {L,byBlock,first:share("first"),last:share("last"),changed:share("revised")};
}



function main() {
  gradientCheck();
  const data=Array.from({length:12},(_,i)=>panel(561000+1000*i,i%3));
  return {data,stops,deeper:aggregate(data,"deeper"),changed:aggregate(data,"changed")};
}

if(typeof module!=="undefined") {
  module.exports={rng,mean,vec,check,cell,init,value,grammar,add,solve,scores,grad,fit,problem,law0,law1,law2,foreign,history,
    variants,refit,supportLoss,unfold,exportGraph,deploy,host,investigate,stops,error,ridge,train,laws,gradientCheck,main};
  if(require.main===module) console.log(JSON.stringify(main()));
}
