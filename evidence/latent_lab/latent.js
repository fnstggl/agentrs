'use strict';
// A register update has one two-bit truth table per opaque input.
// The first bit gives the destination from zero, the next from one.
const N=4096;
const step=(g,x,s)=>(g >>> (2*x+s))&1;
const codes=Array.from({length:N},(_,i)=>i);
const masks=Array.from({length:6},(_,x)=>codes.map(g=>(g>>>(2*x))&3));
function role(key,g){
 const a=Math.floor(key/6), b=key%6, bins=[0,0,0,0];
 for(let x=0;x<6;x++)if(x!==a && x!==b)bins[masks[x][g]]++;
 return (a===b?'s':'d')+masks[a][g]+masks[b][g]+bins.join('');
}
const groups=new Map(), pool=[];
for(let k=0;k<36;k++){
 let row=[];
 for(let g=0;g<N;g++){
  const label=role(k,g);
  if(!groups.has(label))groups.set(label,groups.size);
  row.push(groups.get(label));
 }
 pool.push(row);
}
const sizes=new Uint16Array(groups.size);
for(let k of [0,1])for(let j of pool[k])sizes[j]++;
function observe(rows){
 const cells=Array.from({length:42},()=>[]);
 for(let [w,y] of rows){
  if(w.length!==y.length)throw Error('mismatch');
  for(let i=0;i<w.length;i++){
   let k=(i?+w[i-1]:6)*6+(+w[i]);
   cells[k].push([w.slice(0,Math.max(0,i-1)),+y[i]]);
  }
 }
 return cells;
}
function state(g,p){let s=0;for(let c of p)s=step(g,+c,s);return s}
function shrink(list,values,bill){
 let keep=[];
 for(let item of list){
  let g=item>>1, flip=item&1, ok=true;
  for(let [p,v] of values){
   bill.actions+=p.length;
   if((state(g,p)^flip)!==v){ok=false;break}
  }
  if(ok)keep.push(item);else bill.rejected++;
 }
 return keep;
}
function all(values,bill){
 const [p,v]=values[0];
 bill.actions+=N*p.length;
 bill.proposals+=N;
 return shrink(codes.map(g=>2*g+(state(g,p)^v)),values.slice(1),bill);
}
function meter(){return {proposals:0,actions:0,rejected:0,examined:0,expanded:0}}
function train(sets){
 // Empirical Bayes. Only the paid observations supervise the latent graph.
 const examples=[],work=meter();
 let misses=0;
 for(let rows of sets){
  let cells=observe(rows);
  for(let k=0;k<36;k++){
   let c=cells[k];
   if(!c.some(v=>v[1]!==c[0][1]))continue;
   let ids=all(c,work).map(x=>pool[k][x>>1]);
   if(ids.length)examples.push(ids);else misses++;
  }
 }
 let weights=Array.from(sizes,()=>1);
 for(let r=0;r<5;r++){
  const counts=Array.from(sizes,()=>0);
  for(let ids of examples){
   const total=ids.reduce((s,i)=>s+weights[i],0);
   for(let i of ids)counts[i]+=weights[i]/total;
  }
  weights=counts.map((c,i)=>1+4096*c/((examples.length+1)*sizes[i]));
 }
 return {examples:examples.length,misses,work,weights};
}
function init(weights){
 return {weights,rows:[],cells:observe([]),lists:Array(36).fill(null),bill:meter()};
}
function add(a,rows){
 const extra=observe(rows);
 for(let k=0;k<42;k++){
  if(!extra[k].length)continue;
  if(k<36)a.lists[k]=a.lists[k]===null?all(extra[k],a.bill):shrink(a.lists[k],extra[k],a.bill);
  a.cells[k].push(...extra[k]);
 }
 a.rows.push(...rows);
}
function constant(c){
 let n=c.reduce((z,t)=>z+t[1],0);
 return +(2*n>=c.length);
}
function weight(a,k,item){return a.weights[pool[k][item>>1]]}
function build(a){
 const bases=[],edits=[],failed=[];
 const counts=Array.from({length:6},()=>[]);
 a.cells.forEach((c,k)=>counts[k%6].push(...c));
 for(let k=0;k<42;k++){
  const c=a.cells[k], b=constant(c.length?c:counts[k%6]);
  bases.push(b);
  if(!c.some(t=>t[1]!==b))continue;
  let best=-1,score=-1;
  for(let item of a.lists[k]||[]){
   a.bill.examined++;
   const v=weight(a,k,item);
   if(v>score){best=item;score=v}
  }
  if(best>=0)edits.push([k,best]);
  else failed.push(k);
 }
 return {bases,edits,failed};
}
function predict(model,w){
 let prev=6,out='';
 const memory=model.edits.map(()=>0);
 for(let c of w){
  const key=6*prev+(+c);
  let bit=model.bases[key];
  model.edits.forEach(([i,v],j)=>{
   if(i===key)bit=memory[j]^(v&1);
   if(prev<6)memory[j]=step(v>>1,prev,memory[j]);
  });
  out+=bit;prev=+c;
 }
 return out;
}
function claims(a,model){
 // Keep up to four rival circuits per uncontradicted, observed context.
 const rivals=Array.from({length:42},()=>[]);
 for(let k=0;k<36;k++){
  const c=a.cells[k];
  if(!c.length || c.some(t=>t[1]!==c[0][1]))continue;
  const buckets=new Map();
  for(let item of a.lists[k]){
   a.bill.examined++;
   const g=item>>1;
   if(!masks.some(row=>row[g]&1))continue;
   const w=weight(a,k,item);
   // Distinguish programs by the effects of the two bound symbols.
   const signature=pool[k][g];
   if(!buckets.has(signature))buckets.set(signature,{item,w});
  }
  rivals[k]=[...buckets.values()].sort((x,y)=>y.w-x.w||x.item-y.item).slice(0,4);
 }
 return rivals;
}
function choose(a,model,mode,forbidden){
 const rivals=(mode==='missing')?Array.from({length:42},()=>[]):claims(a,model);
 const scoreStep=(p,key)=>{
  if(!a.cells[key].length)return {score:1,alts:[]};
  const alts=[];
  for(let {item,w} of rivals[key]){
   a.bill.actions+=p.length;
   if((state(item>>1,p)^(item&1))!==model.bases[key])alts.push([item,w]);
  }
  return {alts,score:alts.length?1+Math.log(1+alts.reduce((s,v)=>s+v[1],0)):0};
 };
 let beam=[{w:'',score:0,used:[],trials:[]}];
 for(let depth=0;depth<12;depth++){
  const list=[];
  for(let node of beam){
   const p=node.w.slice(0,-1),prev=depth?+node.w.at(-1):6;
   for(let x=0;x<6;x++){
    a.bill.expanded++;
    let key=prev*6+x;
    const w=node.w+x;
    if(depth===11 && forbidden.has(w))continue;
    const t=node.used.includes(key)?{score:0,alts:[]}:scoreStep(p,key);
    list.push({w,score:node.score+t.score,used:t.score?[...node.used,key]:node.used,
     trials:t.alts.length?[...node.trials,[key,depth,t.alts[0][0]]]:node.trials});
   }
  }
  list.sort((a,b)=>b.score-a.score|| (a.w<b.w?-1:a.w>b.w?1:0));
  beam=list.slice(0,32);
 }
 const {w,score,trials}=beam[0];
 const before=predict(model,w);
 const alternatives=trials.map(([k,t,v])=>{
  const graph={...model,edits:[...model.edits,[k,v]]};
  const pred=predict(graph,w);
  if(pred[t]===before[t])throw Error('non-dissent');
  return {k,t,v,pred};
 });
 return {w,before,score,alternatives,oldConsistent:!model.edits.length&&!model.failed.length};
}
module.exports={train,init,add,build,predict,choose,step,groups:[...groups.keys()]};
