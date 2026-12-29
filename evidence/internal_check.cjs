'use strict';
const Z=require('./internal_panel.cjs'),P=require('./prior.cjs'),I=require('./internal.cjs'),M=require('./moment.cjs'),
 F=require('./transit_panel.cjs'),T=require('./temporal.cjs');
function value(t,c){
 if(typeof t==='string')return c[t];
 const [op,l,r]=t,x=value(l,c),y=value(r,c);
 switch(op){case'+':return x+y;case'-':return x-y;case'*':return x*y;default:throw Error('syntax')}
}
function compose(t,ops,z,a,x,output){
 let tail=0;
 function f(t,pos){
   if(Number.isInteger(t))return x[t];
   const l=f(t[1],pos+'L'),r=f(t[2],pos+'R');
   const q=M.apply(ops[t[0]],l,r);
   if(!z||z.at!==pos)return q;
   const vars={u:x[12],v:x[13],one:1,a:l,b:r,z:q};
   const extra=a*value(z.field,vars)*value(z.local,vars);
   if(!output)return q+extra;
   tail=extra;return q;
 }
 return f(t,'')+tail;
}
function score(base,z,output,X,Y,w){
 const vals=z?I.levels:[0];
 let err=Infinity,win;
 for(const a of vals){
   const f=x=>compose(base.tree,base.ops,z,a,x,output);
   const data=X.map(f),m=P.avg(data),v=P.avg(Y);
   let sum=0,den=.003;
   for(let j=0;j<data.length;j++){
     sum+=(data[j]-m)*(Y[j]-v);den+=(data[j]-m)**2;
   }
   const slope=sum/den,fn=x=>v+slope*(f(x)-m);
   const loss=Y.reduce((s,y,j)=>s+(y-v-slope*(data[j]-m))**2,0)+.003*slope**2;
   if(loss<err){err=loss;win=fn}
 }
 return P.avg(w.query.map((x,j)=>(win(x)-w.truth[j])**2));
}
function check(h,row){
 let count=0,max=0;
 function near(a,b){const d=Math.abs(a-b);if(!(d<1e-8))throw Error('numeric '+[h.id,a,b]);max=Math.max(d,max);count++}
 function equal(a,b){if(JSON.stringify(a)!==JSON.stringify(b))throw Error('mismatch '+h.id)}
 equal(h.id,row.id);
 const b=Z.inherited(h),{p,worlds,hidden}=Z.experiment(h.id),L=I.language(b.tree);
 const live=I.compile(b,p);
 equal(live.count,row.count);equal(row.count,3361);
 let matched=0,edits=0;
 for(const [k,w] of Object.entries(worlds)){
   const r=row.record[k],a=r.result;
   equal(w.first,p.y);equal(r.trace[0].slice(0,4),row.record.stable.trace[0].slice(0,4));
   const cross=worlds[{stable:'outer',outer:'stable',middle:'deep',deep:'middle'}[k]];
   const ids=a.active.ids;
   const restore=live.solve(i=>w.replies[i],ids);
   equal(restore.trace,r.trace);equal(restore.edits,a.active.edits);
   equal(live.solve(i=>cross.replies[i],ids).edits,a.cross.edits);
   if(k==='middle'||k==='deep'){
     const success=+(a.active.depth===(k==='middle'?1:2));
     matched+=success;edits+=+(a.active.depth>=0);
   }
   equal(ids,a.outerSame.ids);equal(ids,a.cross.ids);equal(ids,a.keep.ids);equal(a.grid.ids,T.ar(8));
   for(const [arm,z] of Object.entries(a)){
     if(new Set(z.ids).size!==8||z.ids.some(i=>!Number.isInteger(i)||i<0||i>23))throw Error('purchase');
     equal(z.edits[0],0);
     const X=p.X.slice(),Y=p.y.slice();
     for(let i=0;i<=8;i++){
       near(score(b,L[z.edits[i]],arm.startsWith('outer'),X,Y,w),z.loss[i]);
       if(i<8){X.push(p.offers[z.ids[i]]);Y.push(w.replies[z.ids[i]])}
     }
     near(score(b,L[z.edits[8]],arm.startsWith('outer'),p.X.concat(p.offers),p.y.concat(w.replies),w),z.cold);
   }
   near(score(b,L[r.restart],false,p.X.concat(p.offers),p.y.concat(w.replies),w),r.ref);
 }
 return {id:h.id,count,max,exact:JSON.stringify(hidden)===JSON.stringify(b.tree),matched,edits};
}
if(require.main===module)for(const file of process.argv.slice(2)){
 const H=Z.read(file.replace('internal_','propagate_')),rows=Z.read(file);
 if(H.length!==rows.length)throw Error('archive');
 for(let i=0;i<H.length;i++)console.log(JSON.stringify(check(H[i],rows[i])));
}
module.exports={check,score,compose};
