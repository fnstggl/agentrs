'use strict';
// Host only. Each answer concerns the boundary at the latest press.
const letters = [
 ['a','\u0301','\u200d','\u{1f469}','\u{1f1e6}','\u{1f1e8}'],
 ['a','1',':',',','\u0301','_']
];
const kinds=['grapheme','word','keep','inverse'];
const endpoints=letters.map((_,i)=>new Intl.Segmenter('en',{granularity:kinds[i]}));
function random(id){
 let x=id|0;
 return n=>{x=Math.imul(x,1664525)+1013904223|0;return Math.floor((x>>>0)*n/4294967296)};
}
function perm(rng){
 const a=[0,1,2,3,4,5];
 for(let i=5;i;i--){const j=rng(i+1); [a[i],a[j]]=[a[j],a[i]]}
 return a.join('');
}
function stream(rng,n){return Array.from({length:n},()=>rng(6)).join('')}
function tape(block){
 const r=random(block*17171+521), rows=[], used=new Set();
 while(rows.length<32){
  let w=rows.length<8?perm(r).repeat(2):stream(r,12);
  if(!used.has(w)){used.add(w);rows.push(w)}
 }
 return rows;
}
function goals(block){
 const r=random(block*7919+1027), words=new Set();
 while(words.size<128)words.add(stream(r,24));
 return [...words];
}
function run(k,code,w,expected=null,bill=null){
 let s='',out='',last=6;
 for(let c of w){
  let p=+code[c],bit;
  if(k<2){
   const start=s.length;
   s+=letters[k][p];
   bit=+(endpoints[k].segment(s).containing(start).index===start);
  }else bit=(+(last!==p))^(k-2);
  if(bill)bill.calls++;
  if(expected!==null && +expected[out.length]!==bit)return null;
  out+=bit;
  last=p;
 }
 return out;
}
function service(block,k){
 const code=perm(random(block*37099+97));
 return w=>run(k,code,w);
}
function* permutations(left='012345',p=''){
 if(!left.length)yield p;
 for(let c of left)yield* permutations(left.replace(c,''),p+c);
}
function expert(rows){
 const bill={calls:0,viable:0}, matches=[];
 for(let k=0;k<4;k++){
  for(let code of k<2?permutations():['012345']){
   if(rows.every(([w,y])=>run(k,code,w,y,bill)!==null))matches.push([k,code]);
  }
 }
 if(!matches.length)throw Error('no library solution');
 bill.viable=matches.length;
 const [k,code]=matches[0];
 return {bill,k,code,predict:w=>run(k,code,w)};
}
function score(f,questions){
 let whole=0,bits=0,final=0;
 for(let [w,y] of questions){
  let pred=f(w);
  if(pred.length!==y.length)throw Error('length');
  whole+=+(y===pred);
  for(let i=0;i<y.length;i++)bits+=+(pred[i]===y[i]);
  final+=+(pred.at(-1)===y.at(-1));
 }
 return {whole,bits,final};
}
function history(rows,depth){
 const count=new Map();
 function update(h,c,v){
  const key=h+':'+c;
  if(!count.has(key))count.set(key,[0,0]);
  count.get(key)[v]++;
 }
 for(let [w,y] of rows){
  let h='^'.repeat(depth);
  for(let i=0;i<w.length;i++){
   for(let j=0;j<=depth;j++)update(h.slice(j),w[i],+y[i]);
   h=(h+w[i]).slice(-depth);
  }
 }
 let loss=0;
 for(let [k,[a,b]] of count)if(k.length===depth+2)loss+=Math.min(a,b);
 function predict(w){
  let h='^'.repeat(depth),s='';
  for(let x of w){
   let y=1;
   for(let j=0;j<=depth;j++){
    const a=count.get(h.slice(j)+':'+x);
    if(a && a[0]!==a[1]){y=+(a[1]>a[0]);break}
   }
   s+=y;h=(h+x).slice(-depth);
  }
  return s;
 }
 return {predict,loss};
}
function pilot(block,k){
 const f=service(block,k),rows=tape(block).map(w=>[w,f(w)]);
 const run=[8,16,32].map(n=>{
  const d=rows.slice(0,n);
  return {n,adj:history(d,1),longer:history(d,2),library:expert(d)};
 });
 const question=goals(block).map(w=>[w,f(w)]);
 return {block,k,rows,results:run.map(({n,adj,longer,library})=>({
  n,error:[adj.loss,longer.loss],adj:score(adj.predict,question),longer:score(longer.predict,question),
  library:score(library.predict,question),work:library.bill,chosen:[library.k,library.code]
 }))};
}
module.exports={service,kinds,random,perm,stream,tape,goals,expert,score,history,pilot};
