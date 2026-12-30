'use strict';
const {Editor,run,compile}=require('./editor');
const policy=require('./policy.json');
const runnerUp=policy.trials.filter(t=>t.j!==0).sort((a,b)=>b.value-a.value)[0].w;
function plan(gs,rows,avoid,bill){
 const seen=gs.map(g=>{
  const known=new Set();
  for(let [w] of rows){
   let s=0;
   for(let c of w){const key=6*s+(+c);known.add(key);s=g.dest[key];bill.scans++}
  }
  return known;
 });
 const m=gs.length;
 let beam=[{w:'',s:gs.map(()=>0),y:gs.map(()=>''),bonus:0,nov:gs.map(()=>0n)}];
 for(let i=0;i<12;i++){
  const next=[];
  for(let p of beam)for(let x=0;x<6;x++){
   const w=p.w+x;if(avoid.has(w))continue;
   const s=[],y=[],nov=[],counts=new Map();
   let ties=0,bonus=p.bonus;
   for(let j=0;j<m;j++){
    const key=p.s[j]*6+x,flag=1n<<BigInt(key);
    if(!(p.nov[j]&flag)&&!seen[j].has(key))bonus++;
    nov.push(p.nov[j]|flag);
    s.push(gs[j].dest[key]);const resp=p.y[j]+gs[j].emit[key];
    y.push(resp);const n=counts.get(resp)||0;ties+=n;counts.set(resp,n+1);
    bill.forecasts++;
   }
   next.push({w,s,y,bonus,nov,ties});
  }
  next.sort((a,b)=>a.ties-b.ties||b.bonus-a.bonus);
  const dst=new Set(),best=[],extra=[];
  for(let q of next){
   const key=q.s.join(',');
   if(dst.has(key))extra.push(q);else{best.push(q);dst.add(key)}
  }
  beam=best.concat(extra).slice(0,16);bill.discarded+=next.length-beam.length;
 }
 return beam[0].w;
}
function exportGraph(g,arm='live'){
 return g?compile(g,arm):null;
}
function inspect(m,fuel){
 const status=m.advance(fuel,16);
 const gs=m.view().map(o=>o.g);
 for(let g of gs)for(let [w,y] of m.rows)if(run(g,w)!==y)throw Error('fit');
 return {status,gs,work:{...m.work}};
}
class Episode{
 constructor(first,spares,active=true,weights=policy.w){
  this.m=new Editor(weights);this.m.add(first);
  this.spares=spares;this.active=active;
  this.avoid=new Set(first.map(r=>r[0]).concat(spares));
  this.log=[];this.planBill={scans:0,forecasts:0,discarded:0};
 }
 propose(){
  if(this.offer||this.log.length>=8)throw Error('turn');
  const {gs,status,work}=inspect(this.m,2000);
  const w=gs.length&&this.active?plan(gs,this.m.rows,this.avoid,this.planBill):this.spares[this.log.length];
  this.avoid.add(w);
  const predictions=gs.map(g=>run(g,w));
  this.offer=JSON.stringify({w,predictions,status,work});
  return this.offer;
 }
 observe(y){
  if(!this.offer||!/^[01]{12}$/.test(y))throw Error('response');
  const event=JSON.parse(this.offer);
  this.log.push({...event,y});this.m.add([[event.w,y]]);this.offer=null;
 }
 lock(){
  if(this.log.length!==8||this.m.rows.length!==16||this.locked)throw Error('not ready');
  const a=inspect(this.m,8000),g=a.gs[0];
  this.locked={status:a.status,work:a.work,raw:exportGraph(g),size:g?.size||0,
   cut:exportGraph(g,'cut'),sham:exportGraph(g,'sham'),restore:g?compile(JSON.parse(JSON.stringify(g))):null};
  return this.locked;
 }
 finish(late){
  if(!this.locked||this.m.rows.length!==16||late.length!==16)throw Error('no lock');
  this.m.add(late);
  const a=inspect(this.m,8000);
  return {log:this.log,plan:this.planBill,locked:this.locked,
   revised:{status:a.status,work:a.work,raw:exportGraph(a.gs[0]),size:a.gs[0]?.size||0}};
 }
}
function controls(rows){
 const out={},n=rows.length;
 for(const name of ['cold','reverse','wide','learned']){
  const m=new Editor(name==='learned'?runnerUp:policy.w);
  m.add(name==='reverse'?rows.slice().reverse():rows);
  const a=inspect(m,(n===16?24000:32000)*(name==='wide'?4:1));
  out[name]={status:a.status,raw:exportGraph(a.gs[0]),size:a.gs[0]?.size||0,work:a.work};
 }
 const hist=Array(6).fill(0);
 for(let [w,y] of rows)for(let i=0;i<w.length;i++)hist[+w[i]]+=+y[i]?1:-1;
 const base={size:1,dest:Array(6).fill(0),emit:hist.map(x=>+(x>0))};
 out.fixed={raw:compile(base)};
 out.constant={raw:compile({...base,emit:Array(6).fill(0)})};
 return out;
}
module.exports={Episode,controls};
