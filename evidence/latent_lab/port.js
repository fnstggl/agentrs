'use strict';
// Diagnose differences without changing the archived search.
const fs=require('fs'), assert=require('assert/strict');
const {casefile}=require('./trial'), {service,goals}=require('./host');
const {practice}=require('./practice'), {inspect}=require('./check');
const data=require('./practice.json');
const read=n=>fs.readFileSync(__dirname+'/'+n+'.jsonl','utf8').trim().split('\n').map(JSON.parse.bind(null)) ;
function changes(a,b,path='',out=[]){
 if(a===b)return out;
 if(a && b && typeof a==='object' && typeof b==='object'){
  for(const k of new Set([...Object.keys(a),...Object.keys(b)]))changes(a[k],b[k],path+'/'+k,out);
 }else out.push([path,a??null,b??null]);
 return out;
}
function* rows(){
 for(let b=201;b<=208;b++)for(let part of ['a','b'])yield* read('block'+b+part);
}
if(process.argv.includes('--held')){
 for(const {block,k} of rows()){
  const f=service(block,k);
  console.log(JSON.stringify([block,k,goals(block).map(w=>[w,f(w)])]));
 }
}else{
 assert.deepEqual(practice(),data);
 for(const r of rows()){
  const {block,k}=r;
  const re=casefile(block,k,data.model.weights);
  const arms=Object.keys(r.arms).map(name=>{
   const a=r.arms[name],b=re.arms[name];
   const pw=x=>x.log.map(([e])=>e.w);
   return {name,purchases:JSON.stringify(pw(a))===JSON.stringify(pw(b)),lock:!changes(a.lock,b.lock).length};
  });
  const diff=changes(r,re);
  const graded=changes(read('grades'+k)[block-201],inspect(re));
  console.log(JSON.stringify({block,k,arms,diff,graded}));
 }
}
