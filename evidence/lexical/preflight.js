'use strict';
const {Episode,controls}=require('./live');
const {test}=require('./numeric');
// Small, separate integer VM for portability. Python D01 replay remains required.
function refit(raw,rows){
 if(!raw)return null;
 const g=JSON.parse(raw);
 function predict(w){
  let s=g.initial.slice(),out='';
  for(let x of w){
   const next=s.slice(),v=[];
   for(let [op,a,b,c] of g.nodes){
    switch(op){
     case 'input':v.push(+x);break;
     case 'constant':v.push(a);break;
     case 'read':v.push(s[a]);break;
     case 'affine':v.push(v[a]*b+c);break;
     case 'combine':v.push(v[a]+v[b]);break;
     case 'gather':v.push(b[v[a]]);break;
     case 'write':next[a]=v[b];v.push(null);break;
     default:throw Error('op');
    }
   }
   s=next;out+=v[g.out];
  }
  if(out.length!==w.length||!/^[01]+$/.test(out))throw Error('result');
  return out;
 }
 const h=[0,0];
 for(let [w,y] of rows){
  const z=predict(w);for(let j=0;j<w.length;j++)h[+z[j]]+=+y[j]?1:-1;
 }
 const head=h.map(x=>+(x>0));
 return {head,answer:w=>[...predict(w)].map(c=>head[+c]).join('')};
}
function grade(raw,rows,held){
 const m=refit(raw,rows);if(!m)return [0,0,null];
 let bits=0,whole=0;
 for(let [w,y] of held){
  const z=m.answer(w);
  whole+=+(z===y);for(let i=0;i<w.length;i++)bits+=+(z[i]===y[i]);
 }
 return [whole,bits,m.head];
}
function exercise(i){
 const {words,queries,answer}=test(i);
 const rows=words.map(w=>[w,answer(w)]);
 function episode(active){
  const session=new Episode(rows.slice(0,8),words.slice(8),active);
  for(let j=0;j<8;j++){
   const req=JSON.parse(session.propose());session.observe(answer(req.w));
  }
  session.lock();
  return session.finish(rows.slice(16));
 }
 const active=episode(true),passive=episode(false);
 if(JSON.stringify(active)!==JSON.stringify(episode(true)))throw Error('replay');
 const data=rows.slice(0,8).concat(active.log.map(t=>[t.w,t.y]),rows.slice(16));
 if(new Set(data.map(r=>r[0])).size!==32)throw Error('duplicate');
 const base=controls(data.slice(0,16)),fresh=controls(data);
 const held=queries.map(w=>[w,answer(w)]);
 const grades={};
 for(let n of [16,32]){
  const a=active.locked;
  if(a.restore!==a.raw)throw Error('restore');
  const arms={live:a.raw,cut:a.cut,sham:a.sham,restore:a.restore,passive:passive.locked.raw};
  for(let [name,c] of Object.entries(base))arms[name]=c.raw;
  if(n===32){
   arms.revised=active.revised.raw;arms.passive_revised=passive.revised.raw;
   for(let [name,c] of Object.entries(fresh))arms[name+'_new']=c.raw;
  }
  grades[n]={};
  for(let [name,raw] of Object.entries(arms)){
   const tape=name.startsWith('passive')?rows:data;
   grades[n][name]=grade(raw,tape.slice(0,n),held);
  }
 }
 return {i,active,passive,base,fresh,grades};
}
module.exports={exercise,refit,grade};
if(require.main===module)for(let i=0;i<4;i++)console.log(JSON.stringify(exercise(i)));
