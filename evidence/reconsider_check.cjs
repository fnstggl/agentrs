'use strict';
const B=require('./internal_panel.cjs'),Z=require('./reconsider_panel.cjs'),I=require('./internal.cjs'),
 C=require('./internal_check.cjs'),R=require('./reconsider.cjs'),M=require('./moment.cjs'),P=require('./prior.cjs');
const eq=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error('identity')};
function check(h,record){
 const {base,old,memory}=Z.source(h),arch=R.prior(base.ops,old,memory),s=R.diffuse(arch);
 let count=0,max=0;
 const near=(a,b)=>{const err=Math.abs(a-b);if(!(err<1e-8))throw Error('error '+[h.id,a,b]);count++;max=Math.max(max,err)};
 near(s.reduce((a,b)=>a+b),1);near(arch.reduce((a,b)=>a+b),1);
 // Sum through every old lag of each checked shape independently.
 for(const i of [h.id%960,arch.indexOf(Math.max(...arch))%960]){
   for(let t=0;t<81;t++){
     let mass=.05/arch.length;
     for(let j=0;j<81;j++){
       let p=.95;
       for(let a=1;a<81;a*=3)p*=Math.floor(t/a)%3===Math.floor(j/a)%3?.85:.075;
       mass+=p*arch[j*960+i];
     }
     near(mass,s[t*960+i]);
   }
 }
 eq(h.id,record.id);
 const orig=Z.trials(h.id,false),changed=Z.trials(h.id,true);
 const leaves=t=>typeof t==='number'?[t]:leaves(t[1]).concat(leaves(t[2]));
 const o=leaves(orig.hidden),n=leaves(changed.hidden);
 if(o.filter((v,i)=>n[i]!==v).length!==1)throw Error('mutation');
 const all=e=>e.p.X.concat(e.p.offers,e.worlds.deep.query);
 const before=all(orig);
 for(const [t,x] of all(changed).entries())eq(n.map(j=>x[j]),o.map(j=>before[t][j]));
 for(const [k,trial] of Object.entries({steady:orig,changed})){
   const {p,hidden,worlds}=trial,z=record[k];
   eq(z.hidden,hidden);
   const picks=R.choose(base,arch,p);
   const known=new Map();
   for(const [a,data] of Object.entries(z.record)){
     eq(data.tree,picks[a]);
     const key=JSON.stringify(data.tree);
     if(known.has(key)){eq(data.cases,known.get(key));continue}
     known.set(key,data.cases);
     const b={tree:data.tree,ops:base.ops},L=I.language(b.tree);
     for(const [name,r] of Object.entries(data.cases)){
        const w=worlds[name];
        eq(w.replies,orig.worlds[name].replies);
        if(r.ids.length!==8||new Set(r.ids).size!==8||r.ids.some(x=>x<0||x>=24))throw Error('purchases');
        const X=p.X.concat(r.ids.map(i=>p.offers[i])),Y=p.y.concat(r.ids.map(i=>w.replies[i]));
        near(C.score(b,null,false,p.X,p.y,w),r.loss[0]);
        near(C.score(b,L[r.edit],false,X,Y,w),r.loss[8]);
        near(C.score(b,L[r.edit],false,p.X.concat(p.offers),p.y.concat(w.replies),w),r.cold);
     }
   }
   eq(known.size,z.unique);
 }
 return {id:h.id,count,max};
}
if(require.main===module)for(const file of process.argv.slice(2)){
 const H=B.read(file.replace('reconsider_','probe_')),rows=B.read(file);
 if(H.length!==rows.length)throw Error('archive');
 for(let i=0;i<H.length;i++)console.log(JSON.stringify(check(H[i],rows[i])));
}
