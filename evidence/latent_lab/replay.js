'use strict';
// From evidence/ run node latent_lab/replay.js, optional --search for full induction.
const fs=require('fs');
const read=n=>fs.readFileSync(__dirname+'/'+n,'utf8').trimEnd();
const jsonl=n=>read(n+'.jsonl').split('\n').map(x=>JSON.parse(x));
const eq=(x,y)=>{if(JSON.stringify(x)!==JSON.stringify(y))throw Error('mismatch')};
const {tests}=require('./tests');
const {practice}=require('./practice');
const {casefile}=require('./trial');
const {inspect,sum}=require('./check');
const {diagnosis}=require('./analyze');
const results=[],errors=[];
console.log(tests());
const practiceData=JSON.parse(read('practice.json'));
if(process.argv.includes('--search'))eq(practice(),practiceData);
for(let b=201;b<=208;b++)for(let part of ['a','b']){
 for(let r of jsonl('block'+b+part)){
  if(process.argv.includes('--search'))eq(casefile(b,r.k,practiceData.model.weights),r);
  let checked=inspect(r);
  eq(checked,jsonl('grades'+r.k)[b-201]);
  results.push(checked);
  errors.push({b,k:r.k,...diagnosis(r,checked)});
 }
}
eq(sum(results),JSON.parse(read('summary.json')));
eq(errors.sort((a,b)=>a.k-b.k||a.b-b.b),JSON.parse(read('errors.json')));
console.log('Verified',results.length,'cases');
