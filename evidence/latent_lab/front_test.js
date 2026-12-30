'use strict';
const {Frontier}=require('./frontier'),assert=require('node:assert/strict');
function table(id){return Array.from({length:4},(_,j)=>(id>>(2*j))&3)}
function execute(tab,word){
 let s=0,y='';
 for(let x of word){let i=2*s+Number(x);y+=tab[i]%2;s=Math.floor(tab[i]/2)}
 return y;
}
const bits=(n,i)=>i.toString(2).padStart(n,'0');
const words=Array.from({length:16},(_,i)=>bits(4,i));
const all=Array.from({length:256},(_,i)=>table(i));
const behavior=t=>words.map(w=>execute(t,w)).join('');
const key=new Map(all.map(t=>[t,behavior(t)]));
function covered(f){
 const s=new Set();
 for(let node of f.live){
  const t=[...node.edges];
  function fill(i){
   if(i===t.length){s.add(behavior(t));return}
   if(t[i]>=0)return fill(i+1);
   for(let v=0;v<2*f.k;v++){t[i]=v;fill(i+1)}
   t[i]=-1;
  }
  fill(0);
 }
 return s;
}
let checks=0,visits=0,steps=0,coldVisits=0,coldSteps=0;
for(let [id,t] of all.entries()){
 const f=new Frontier(2,2),prefixes=[];
 for(let j=0;j<5;j++){
  const w=words[(id+7*j)%16],y=execute(t,w);
  const row=[w,y];prefixes.push(row);f.add([row]);
  if(j===0)assert.equal(f.advance(0,300),'paused');
  if(id%2===0)f.advance(1,1);
  assert.equal(f.advance(1000,300),'complete');
  const cold=new Frontier(2,2);cold.add(prefixes);
  assert.equal(cold.advance(1000,300),'complete');
  coldVisits+=cold.work.visits;coldSteps+=cold.work.steps;
  const expected=new Set(all.filter(a=>prefixes.every(([x,b])=>execute(a,x)===b)&&
    (f.k===2||a.every(v=>v<2))).map(a=>key.get(a)));
  const actual=covered(f);
  assert.equal(f.k,cold.k);assert.deepEqual(actual,expected);assert.deepEqual(covered(cold),expected);
  checks++;
 }
 visits+=f.work.visits;steps+=f.work.steps;
}
// A partial completion that filled an unmeasured output with zero must
// remain available when the actual response turns out to be one.
const p=new Frontier(2,2);p.add([['0','0']]);p.advance(10,4);
assert.equal(p.programs(1)[0].emit[1],0);
p.add([['1','1']]);assert.equal(p.advance(10,4),'complete');
assert.equal(p.programs(1)[0].emit[1],1);
p.add([['0','1']]);assert.equal(p.advance(10,4),'impossible');
const tiny=new Frontier(2,2,1);tiny.add([['00','01']]);
assert.equal(tiny.advance(10,4),'memory');assert.equal(tiny.stack.length,1);
tiny.cap=12;assert.equal(tiny.advance(30,6),'complete');
console.log(JSON.stringify({checks,visits,steps,coldVisits,coldSteps}));
