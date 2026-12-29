'use strict';
// Post hoc. Change the policy only at the first decision. Everything else
// sees the real consequences of that action in the original environment.
const H=require('./self_host.cjs'),J=require('./polarity_host.cjs'),B=require('./density_belief.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),L=require('./learn_action.cjs'),
 A=require('./internal_panel.cjs'),assert=require('node:assert/strict'),
 S=require('./self_panel.cjs'),{ar}=require('./temporal.cjs');
const old=ar(6,i=>A.read('self_data_'+i+'.jsonl')).flat(),W=require('./self_weights.json');
function trial(h){
 require('./hinge.cjs').install();
 const {p,cases}=H.family(h.id,J.stream(h.id)),ref=old.find(v=>v.id===h.id);
 const group=W.pupils[ref.block];
 const out={id:h.id,block:ref.block};
 for(const [j,name] of ['related','foreign'].entries()){
   const w=cases[j],results=out[name]={};
   for(let s=0;s<3;s++){
     const theta=group['g3'+s];
     for(const k of ['g3','fixed','g1','wire','wireFirst','wireLater']){
       if(k==='wire'&&s!==0)continue;
       const key=k==='wire'?k:k+s;
       let run;
       if(k==='wireFirst'||k==='wireLater'){
         const b=B.build(h,p),buy=w.instrument(),actions=[],graphs=[];
         for(let t=0;t<4;t++){
            const policy=(k==='wireFirst')===(t===0)?'wire':theta;
            const q=L.design(L.evaluate(b,p),p,t,policy,923133+717*h.id+123*t);
            actions.push(q.x);
            const g=b.next(q.x,buy(q.x),true);
            if(t===1||t===3)graphs.push(JSON.parse(JSON.stringify(g)));
         }
         run={actions,graphs,X:b.X,Y:b.Y};
       }else run=S.run(h,p,w.instrument(),k==='wire'?'wire':group[key]);
       const {actions,graphs:[a,b],X,Y}=run;
       const loss=(g,x,y)=>P.avg(D.cold(g,x,y,w.query).soft.map((v,i)=>(v-w.truth[i])**2));
       const x=Y.length;
       assert.equal(x,12);
       const match=JSON.stringify(b.tree)===JSON.stringify(w.tree);
       const value=results[key]=[loss(a,X.slice(0,10),Y.slice(0,10)),loss(b,X,Y),
        loss(b,X.concat(p.offers.slice(4)),Y.concat(w.replies.slice(4))),
        loss(b,p.X.concat(p.offers.slice(4)),p.y.concat(w.replies.slice(4))),
        +match,+(match&&b.site===w.site),+(!actions[0][12])];
       if(ref[name][key])assert.deepEqual(value.slice(0,3),ref[name][key].slice(0,3));
     }
   }
 }
 return out;
}
if(require.main===module)for(const file of process.argv.slice(2))for(const h of A.read(file))console.log(JSON.stringify(trial(h)));
