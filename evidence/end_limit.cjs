'use strict';
// Evaluator only. Construct valid alternative foreign switch laws. This
// file never supplies the learner with a law, signature or test outcome.
const P=require('./prior.cjs'),H=require('./end_host.cjs'),J=require('./polarity_host.cjs'),
 A=require('./internal_panel.cjs'),{ar}=require('./temporal.cjs'),assert=require('node:assert/strict');
function shuffle(a,r){
 for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
 return a;
}
function draw(r){
 const masks=shuffle(ar(4095,i=>i+1),r).slice(0,7);
 const signs=masks.map(()=>r()<.5?-1:1);
 return {masks,signs};
}
function sign(x){
 let s=1;while(x){s=-s;x&=x-1}return s;
}
function at(f,t,x){
 const a=f.masks.map((v,i)=>f.signs[i]*sign(v&x));
 const maj=(j,n=3)=>Math.sign(a.slice(j,j+n).reduce((s,v)=>s+v,0));
 return t===0?maj(0):t===1?(a[0]===1?a[1]:a[2]):t===2?maj(0,5):Math.sign(maj(0)+maj(3)+a[6]);
}
function change(f,t,m,c){
 const use=i=>t!==1||i!==0;
 const masks=f.masks.map((z,i)=>use(i)?z^m:z),signs=f.signs.map((v,i)=>use(i)?v*c:v);
 if(masks.includes(0)||new Set(masks).size!==7)return null;
 return {masks,signs};
}
function trial(h,v){
 const stream=J.stream(h.id),seed=P.rng(871001+h.id*1111),type=h.id%4;
 assert.deepEqual(shuffle(ar(4096),seed).slice(3072),stream.test);
 draw(seed);
 const source=draw(seed),m=H.family(h.id,stream),original=m.cases[1];
 const twin=H.family(h.id,{...stream,other:x=>-stream.other(x)}).cases[1];
 const offers=m.p.offers.map(x=>x[13]),query=original.query.map(x=>x[13]);
 for(const x of offers.concat(query))assert.equal(at(source,type,x),stream.other(x));
 const delta=query.map((_,i)=>.25*(original.truth[i]-twin.truth[i])**2);
 require('./hinge.cjs').install();
 const E=require('./end_action.cjs'),D=require('./orientation.cjs');
 const chosen=v.foreign.end,actions=chosen[6].map((index,t)=>E.settings(m.p,t,h.id)[index]),actual=actions.map(original.instrument());
 assert.equal(h.id,v.id);assert.deepEqual(actual,chosen[11].map(z=>z[4]));
 const g=require('./density.cjs').read(h,m.p,actions,actual);
 const pred=D.cold(g.bank[g.corrected].graph,m.p.X.concat(actions),m.p.y.concat(actual),original.query).soft;
 const orig=P.avg(pred.map((z,i)=>(z-original.truth[i])**2));
 assert.equal(orig,chosen[1]);
 const out={id:h.id,orig,spread:P.avg(delta),n:query.length};
 for(const count of [1,2,4,8,12,24]){
    const seen=offers.slice(0,count),directions=[];
    for(let j=1;j<4096;j++)if(seen.every(x=>sign(j&(x^seen[0]))===1))directions.push(j);
    let outside=0,valid=0,paired=0,diff=0; const checked=new Map(); let risk=0,gap=0;
    for(const [i,x] of query.entries()){
       // The translation is selected only from predictors, never the masks.
       const j=directions.find(z=>sign(z&(x^seen[0]))===-1);
       if(j===undefined)continue;
       outside++;
       const c=sign(j&seen[0]),other=change(source,type,j,c);
       if(!other)continue;
       assert.deepEqual(change(other,type,j,c),source);
       for(const a of seen)assert.equal(at(other,type,a),at(source,type,a));
       assert.equal(at(other,type,x),-at(source,type,x));
       valid++;paired+=delta[i];diff+=+(delta[i]>1e-20);
       if(count===4){
         if(!checked.has(j)){
           const candidate=H.family(h.id,{...stream,other:z=>at(other,type,z)}).cases[1];
           assert.deepEqual(candidate.first,original.first);
           assert.deepEqual(actions.map(candidate.instrument()),actual);
           checked.set(j,candidate.truth);
         }
         const u=original.truth[i],v=checked.get(j)[i];
         assert.equal(v,twin.truth[i]);
         risk+=.5*((pred[i]-u)**2+(pred[i]-v)**2);
         gap+=(pred[i]-.5*(u+v))**2;
       }
    }
    out[count]={outside,valid,diff,paired:paired/query.length};
    if(count===4){
      assert.ok(Math.abs(risk-paired-gap)<1e-8);
      out.sym={risk:risk/valid,floor:paired/valid,gap:gap/valid,twins:checked.size};
    }
 }
 return out;
}
const saved=ar(8,i=>A.read('end_data_'+i+'.jsonl')).flat();
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h,saved.find(v=>v.id===h.id))));
module.exports={trial};
