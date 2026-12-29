'use strict';
// Learn a program from exported computations alone. Each input yields
// one sequence of op/slot symbols and one estimated time of arrival.
const T=require('./temporal.cjs'),P=require('./prior.cjs'),A=require('./alternatives.cjs'),S=require('./suspect.cjs');
const {ar}=T;
function expand(xs){
 if(xs.length===1)return xs;
 const out=[];
 for(let n=1;n<xs.length;n++)for(const a of expand(xs.slice(0,n)))for(const b of expand(xs.slice(n)))
   for(let j=0;j<2;j++)out.push([j,a,b]);
 return out;
}
function order(xs){
 if(!xs.length)return [[]];
 return xs.flatMap(v=>order(xs.filter(q=>q!==v)).map(q=>[v,...q]));
}
const graph=order(ar(4)).flatMap(expand),G=graph.length,N=81*G;
if(G!==960||new Set(graph.map(JSON.stringify)).size!==G)throw Error('language');
function describe(t){
  const desc=[],lag=[];
  function visit(t,path,ops){
    if(typeof t==='number'){
      const j=t%4;
      desc[j]=[j,path.length,path.at(-1),ops.at(-1),path[0],ops[0],path.reduce((a,b)=>a+b,0)];
      lag[j]=Math.floor(t/4);return;
    }
    for(let side=0;side<2;side++)visit(t[1+side],path.concat(side),ops.concat(t[0]));
  }
  visit(t,[],[]);
  return {desc,lag};
}
const roles=graph.map(t=>describe(t).desc),delay=ar(81,i=>ar(4,j=>Math.floor(i/3**j)%3));
const partitions=[[],...ar(7,i=>[i]),...ar(7,i=>ar(i,j=>[j,i])).flat()];
function old(trees,mode){
  const data=trees.map(describe);
  const count=mode==='early'?2:data.length;
  const indices=mode==='sensor'?[[0]]:mode==='marginal'?[[]]:partitions;
  const rules=indices.map(fields=>{
    const key=x=>fields.reduce((a,i)=>a*5+x[i],0);
    const group=new Map(),initial=.2;
    let score=0;
    for(let i=0;i<count;i++){
      const {desc,lag}=data[i];
      for(let j=0;j<4;j++){
        const k=key(desc[j]),q=group.get(k)||[initial,initial,initial,3*initial];
        const value=mode==='shuffle'?lag[(j+1)%4]:mode==='mislead'?(lag[j]+1)%3:lag[j];
        score+=Math.log(q[value]/q[3]);q[value]++;q[3]++;group.set(k,q);
      }
    }
    const pred=roles.map(g=>g.map(r=>{
      const a=group.get(key(r));return a?a.slice(0,3).map(v=>v/a[3]):[1/3,1/3,1/3];
    }));
    return {score,pred,fields};
  }).sort((a,b)=>b.score-a.score);
  const w=rules.map((r,j)=>mode==='best'?+(j===0):Math.exp(r.score-rules[0].score));
  const total=w.reduce((a,b)=>a+b);
  const mass=new Float64Array(N);
  if(mode==='empty')mass.fill(1);
  else for(let l=0;l<81;l++)for(let g=0;g<G;g++){
    const [a,b,c,d]=delay[l];let v=0;
    for(let j=0;j<rules.length;j++){
      const row=rules[j].pred[g];
      v+=w[j]*row[0][a]*row[1][b]*row[2][c]*row[3][d];
    }
    mass[l*G+g]=.15+.85*81*v/total;
  }
  for(let g=0;g<G;g++){
    let s=0;for(let j=g;j<N;j+=G)s+=mass[j];
    if(!(Math.abs(s-81)<1e-7))throw Error('unnormalized memory');
  }
  return {mass,top:rules[0].fields,confidence:w[0]/total};
}
function paths(t){
 const a=[];
 function walk(z,s){
   if(typeof z==='number'){a[z%4]=s;return}
   walk(z[1],s.concat(2*z[0]));walk(z[2],s.concat(2*z[0]+1));
 }
 walk(t,[]);return a;
}
const codes=graph.map(paths);
function read(trees){
 const data=[];
 for(const t of trees){
   const d=describe(t);
   paths(t).forEach((path,j)=>data.push({path,y:d.lag[j]}));
 }
 return data;
}
function run(model,path){
 let s=model[0];
 for(const k of path)s=model[1+3*k+s];
 return s;
}
function search(data,mode){
 // Rows of a transition program map three possible sensor times to
 // three outputs. Share their values across all depths and examples.
 const rows=[];
 for(let i=0;i<27;i++){
   const a=ar(3,j=>Math.floor(i/3**j)%3);
   if(mode==='sum'&&a.some((x,j)=>x!==(a[0]+j)%3))continue;
   if(mode==='perm'&&new Set(a).size!==3)continue;
   rows.push(a);
 }
 const n=3*rows.length**4,err=new Uint8Array(n),hist=ar(data.length+1,()=>0);
 const m=new Uint8Array(13);
 function decode(j){
   m[0]=j%3;j=Math.floor(j/3);
   for(let k=0;k<4;k++){
     const row=rows[j%rows.length];j=Math.floor(j/rows.length);
     for(let p=0;p<3;p++)m[1+3*k+p]=row[p];
   }
 }
 const seq=data.map(q=>q.path),labels=data.map(q=>q.y);
 for(let j=0;j<n;j++){
   decode(j);
   let cost=0;
   for(let i=0;i<seq.length;i++){
     let s=m[0];const path=seq[i];
     for(let k=0;k<path.length;k++)s=m[1+path[k]*3+s];
     cost+=+(s!==labels[i]);
   }
   err[j]=cost;hist[cost]++;
 }
 // Each exported delay can be wrong. Likelihood .90 vs .05 per alternative.
 const low=hist.findIndex(v=>v),weight=hist.map((v,k)=>18**(low-k));
 const total=hist.reduce((a,x,k)=>a+x*weight[k],0);
 const models=[];let cur=0,before=0;
 for(let b=0;b<64;b++){
   const goal=(b+.5)*total/64;
   while(cur+1<n&&before+weight[err[cur]]<goal)before+=weight[err[cur++]];
   decode(cur);models.push(Array.from(m));
 }
 return {models,n,low,best:hist[low],evidence:Math.log(total/n)-low*Math.log(18)};
}
function distribution(models){
 const mass=new Float64Array(N).fill(.15);
 for(let g=0;g<G;g++)for(const m of models){
   const paths=codes[g];let id=0;
   for(let i=3;i>=0;i--)id=id*3+run(m,paths[i]);
   mass[id*G+g]+=.85*81/models.length;
 }
 return {mass};
}
function lookup(data){
 const mass=new Float64Array(N),map=new Map();
 for(const {path,y} of data){
   const s=path.join(''),v=map.get(s)||[.2,.2,.2,.6];v[y]++;v[3]++;map.set(s,v);
 }
 for(let g=0;g<G;g++){
   const u=codes[g].map(p=>map.get(p.join(''))||[1,1,1,3]);
   for(let i=0;i<81;i++){
     let q=1;for(let j=0;j<4;j++)q*=u[j][delay[i][j]]/u[j][3];
     mass[i*G+g]=.15+.85*81*q;
   }
 }
 return {mass};
}
function memories(trees){
 const data=read(trees),mem={empty:{mass:new Float64Array(N).fill(1)},role:old(trees,'all'),lookup:lookup(data)},searches={};
 for(const k of ['sum','perm','two','cross','all']){
   const obs=k==='two'?data.slice(0,8):k==='cross'?data.map((d,i)=>({...d,y:data[i-i%4+(i+1)%4].y})):data;
   const r=search(obs,k);
   const {models,...stat}=r;
   searches[k]={...stat,distinct:new Set(models.map(JSON.stringify)).size};
   mem[k]=distribution(models);
   if(k==='all')searches[k].models=models;
 }
 for(const v of Object.values(mem))for(let g=0;g<G;g++){
   let s=0;for(let i=g;i<N;i+=G)s+=v.mass[i];if(Math.abs(s-81)>1e-7)throw Error('normalization');
 }
 return {mem,searches};
}
function compiler(p,ops){
  const X=p.X.concat(p.offers),cols=new Map(),fits=new Map();
  function column(i){
    if(cols.has(i))return cols.get(i);
    const out=new Float64Array(i<8?G:N),seen=new Map();
    for(let h=0;h<(i<8?1:81);h++){
      const x=delay[h].map((l,j)=>X[i][4*l+j]),s=x.join(',');
      if(seen.has(s)){const j=seen.get(s);out.set(out.subarray(j,j+G),h*G);continue}
      seen.set(s,h*G);
      for(let g=0;g<G;g++)out[h*G+g]=S.value(graph[g],ops,x);
    }
    cols.set(i,out);return out;
  }
  function fit(ids,y){
    const key=ids.join(':');
    if(fits.has(key))return fits.get(key);
    const n=y.length,m=n===8?G:N,Z=ids.map(column),u=P.avg(y),ss=y.reduce((s,v)=>s+(v-u)**2,0);
    const a=new Float64Array(m),b=new Float64Array(m),log=new Float64Array(m);
    let best=-Infinity;
    for(let j=0;j<m;j++){
      let s=0,q=0,r=0;
      for(let k=0;k<n;k++){
        const z=Z[k][k<8?j%G:j];s+=z;q+=z*z;r+=z*(y[k]-u);
      }
      const v=Math.max(0,q-s*s/n);a[j]=r/(v+.002);b[j]=u-a[j]*s/n;
      log[j]=-.5*Math.log1p(v/.002)-.5*(n+3)*Math.log(.006+Math.max(0,ss-a[j]*r));
      best=Math.max(best,log[j]);
    }
    for(let j=0;j<m;j++)log[j]=Math.exp(log[j]-best);
    const fit={a,b,log,m};fits.set(key,fit);return fit;
  }
  function solve(mem,n=4,forced=null){
    const ids=ar(8),y=p.y.slice(),free=ar(24),trace=[],trees=[];
    function next(ask){
      const {a,b,log,m}=fit(ids,y),w=new Float64Array(N);
      let total=0,best=0;
      for(let j=0;j<N;j++){total+=w[j]=log[j%m]*mem.mass[j];best=Math.max(best,w[j])}
      function draw(k){
        let j=0,s=0;return ar(k,i=>{
          const target=total*(i+.5)/k;while(j+1<N&&s+w[j]<target)s+=w[j++];
          return {tree:T.bind(graph[j%G],delay[Math.floor(j/G)]),ops,j};
        });
      }
      const reps=draw(16),samples=draw(64);
      trees.push(A.choose(reps,ids.map(i=>X[i]),y,p.offers).tree);
      if(!ask)return;
      const state={peak:best/total,forecast:k=>samples.map(({tree,j})=>a[j%m]*S.value(tree,ops,p.offers[k])+b[j%m])};
      const choices=T.rank(state,free),c=forced?choices.find(v=>v.id===forced[trace.length]):T.pick(choices,'info');
      const z=ask(c.id);trace.push([c.id,c.mu,c.variance,z]);free.splice(free.indexOf(c.id),1);ids.push(c.id+8);y.push(z);
    }
    return ask=>{for(let i=0;i<n;i++)next(ask);next(null);return {trace,trees}};
  }
  return {solve,count:()=>fits.size};
}
module.exports={graph,paths,describe,read,run,search,distribution,memories,compiler};
