'use strict';
const D=require('./devices'),{study,revise,controls,hash}=require('./study');
const fs=require('node:fs'),assert=require('node:assert/strict');
function write(name,value){fs.writeFileSync(name,JSON.stringify(value)+'\n',{flag:'wx'})}
for(let id=401;id<=404;id++){
 const start=process.cpuUsage(),{bank,result}=D.history(id);
 write('teacher'+id+'.json',{bank,result,cpu:process.cpuUsage(start)});
 for(let kind of ['binary','ternary','keep','relabel']){
  const f=D.fixture(id,kind),rows=f.words.map(w=>[w,f.answer(w)]),late=rows.slice(16);
  const record={id,kind,bank};
  for(const active of [true,false]){
   const before=process.cpuUsage(),data=rows.slice(0,8),commits=[];
   const ask=(w,msg)=>{
    const event=JSON.parse(msg);
    assert(w===event.w&&/^[0-5]{12}$/.test(w)&&data.every(r=>r[0]!==w));
    assert(!late.some(r=>r[0]===w)&&event.predictions.every(y=>/^[01]{12}$/.test(y)));
    commits.push(hash(event));
    const y=f.answer(w);data.push([w,y]);return y;
   };
   const s=study(bank,rows.slice(0,8),f.words.slice(8,16),ask,active);
   const {raw,planner,bill,log}=s;
   const cpu16=process.cpuUsage(before),more=revise(s,late);
   const cpu32=process.cpuUsage(before);
   record[active?'active':'passive']={log,planner,bill,raw,more,cpu16,cpu32,commits};
   if(active){
    record.at16=controls(bank,data);
    record.at32=controls(bank,data.concat(late));
   }
  }
  assert.equal(record.active.log[0].models,record.passive.log[0].models);
  const name='pilot'+id+kind+'.json';write(name,record);
  console.log(name,fs.statSync(name).size);
 }
}
