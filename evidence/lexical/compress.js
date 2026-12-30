'use strict';
const {run,compile}=require('./editor');
function trie(rows){
 const nodes=[],ids=new Map();
 function node(w){
  if(!ids.has(w)){
   ids.set(w,nodes.length);
   nodes.push({w,d:Array(6).fill(-1),y:Array(6).fill(-1)});
  }
  return ids.get(w);
 }
 node('');
 for(let [w,y] of rows){
  if(!/^[0-5]+$/.test(w)||!/^[01]+$/.test(y)||w.length!==y.length)throw Error('row');
  let i=0;
  for(let j=0;j<w.length;j++){
   let x=+w[j],q=nodes[i],v=+y[j];
   if(q.y[x]>=0&&q.y[x]!==v)throw Error('contradiction');
   q.y[x]=v;i=q.d[x]=node(w.slice(0,j+1));
  }
 }
 return nodes;
}
function meter(){return {trie:0,tries:0,inspect:0,unions:0,rejected:0,merged:0,promoted:0,prior:0}}
function state(g,w){
 let s=0;
 for(let c of w)s=g.dest[6*s+(+c)];
 return s;
}
// Trial identification of two prefixes forces every same-action pair
// of children to be identified too. A single contradictory bit vetoes
// the entire merge, not just an output. Trial changes are copy-on-write.
function join(pool,left,right,b){
 b.tries++;
 const owners=new Map(),dirty=new Map(),queue=[[left,right]];
 const find=i=>{while(owners.has(i))i=owners.get(i);return i};
 let overlap=0;
 for(let [u,v] of queue){
  let a=find(u),c=find(v);
  if(a===c)continue;
  // Smaller representative always wins. The red root stays at 0.
  if(c<a)[a,c]=[c,a];
  const A=dirty.get(a)||pool.get(a),B=dirty.get(c)||pool.get(c);
  const y=A.y.slice(),d=A.d.slice();b.unions++;
  owners.set(c,a);
  for(let x=0;x<6;x++){
   b.inspect++;
   if(B.d[x]<0)continue;
   if(d[x]<0){d[x]=B.d[x];y[x]=B.y[x];continue}
   if(y[x]!==B.y[x]){b.rejected++;return null}
   overlap++;
   queue.push([d[x],B.d[x]]);
  }
  dirty.set(a,{w:A.w,y,d});
 }
 return {overlap,owners,dirty,find};
}
function infer(rows,old,b,style='evidence'){
 const tree=trie(rows),pool=new Map(tree.map((v,i)=>[i,v]));
 b.trie+=pool.size;
 let red=new Set([0]);
 const inherited=new Map();
 if(old)for(let [i,p] of pool){
  inherited.set(i,state(old,p.w));b.prior+=p.w.length;
 }
 while(true){
  const blue=new Set();
  for(let r of red)for(let t of pool.get(r).d)if(t>=0&&!red.has(t))blue.add(t);
  if(!blue.size)break;
  let promotion=-1,best=null,top=-Infinity;
  for(let q of blue){
   let compatible=false;
   for(let r of red){
    const trial=join(pool,r,q,b);if(!trial)continue;
    compatible=true;
    const kept=old&&inherited.get(q)===inherited.get(r)?1:0;
    const score=style==='first'?0:trial.overlap+0.75*kept;
    if(score>top){top=score;best=trial}
    if(style==='first')break;
   }
   if(!compatible){promotion=q;break}
   if(style==='first')break;
  }
  if(promotion>=0){red.add(promotion);b.promoted++;continue}
  const {find,dirty,owners}=best;b.merged++;
  for(let [i,p] of dirty)pool.set(i,p);
  for(let i of owners.keys())pool.delete(i);
  for(let p of pool.values())for(let x=0;x<6;x++)if(p.d[x]>=0)p.d[x]=find(p.d[x]);
  red=new Set([...red].map(find));
 }
 const index=new Map([...pool.keys()].map((v,i)=>[v,i]));
 const dest=[],emit=[];
 for(let [i,p] of pool){
  const defaultBit=+(p.y.reduce((s,y)=>s+(y<0?0:y*2-1),0)>0);
  for(let x=0;x<6;x++){
   dest.push(index.get(p.d[x])??index.get(i));emit.push(p.y[x]===-1?defaultBit:p.y[x]);
  }
 }
 const g={size:index.size,emit,dest};
 if(rows.some(([w,y])=>run(g,w)!==y))throw Error('bad compression');
 return g;
}
// A direct certificate: two access words share a latent state under the
// provisional graph but require opposite readings for the next action.
function certificate(g,rows,offer,y){
 const {w,at,predictions}=offer;
 if(y[at]===predictions[0][at])return null;
 const p=w.slice(0,at),s=state(g,p),x=w[at];
 for(let [w0,y0] of rows){
  for(let i=0;i<w0.length;i++){
   const q=w0.slice(0,i);
   if(w0[i]===x&&y0[i]!==y[at]&&state(g,q)===s)
    return {p,q,x,observed:y[at],prior:y0[i]};
  }
 }
 throw Error('unsupported distinction');
}
function verify(g,proof){
 const {p,q,x,observed,prior}=proof;
 if(state(g,p)===state(g,q)||run(g,p+x).at(-1)!==observed||run(g,q+x).at(-1)!==prior)
  throw Error('lost distinction');
}
function sever(g,proof){
 const {p,q}=proof;
 // Collapse a certified distinction. Redirect only the last incoming
 // edge of one access path. Check the collapse on the modified graph.
 for(let [a,b] of [[p,q],[q,p]]){
  if(!a.length)continue;
  const key=6*state(g,a.slice(0,-1))+(+a.at(-1));
  const cut={...g,dest:g.dest.slice()};cut.dest[key]=state(g,b);
  if(state(cut,p)===state(cut,q))return {key,raw:compile(cut)};
 }
 return null;
}
module.exports={infer,certificate,verify,sever,meter,state};
