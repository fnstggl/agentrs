'use strict';
function experiment(P) {
  const {verify,source,deck,policy,pool,before,score,count,compose,learn,bill,build,fresh,fit,post,pred}=P;
  function uncouple(memory){
    const gates=[...new Set(memory.flat())].sort((a,b)=>a-b);
    return gates.flatMap(a=>gates.map(b=>[a,b]));
  }
  function oracle(s,k) {
    if(k!=='stagger'&&k!=='parity')return policy(s,k);
    const [G,A,B,C,D,E,F]=source(s).sample(11,7,1);
    return x=>{
      const g=x>>G&1,a=x>>A&1,b=x>>B&1,c=x>>C&1,d=x>>D&1,e=x>>E&1,f=x>>F&1,h=x&1;
      if(k==='parity')return g?((h^a)|(c^f)):((d^e)|(b^f));
      return g?(((h|a)&c)|f):(((d&e)|b)&f);
    };
  }
  // The only label interface during investigation. No arbitrary predicate access.
  function purchase(s,k) {
    const actual=oracle(s,k);
    let log=[];
    return x=>{
      verify(log.length<32 && new Set(x).size===31 && x.length===31);
      verify(x.every(v=>Number.isInteger(v)&&v>=0&&v<4096));
      const key=x.slice().sort((a,b)=>a-b).join(',');
      verify(!log.includes(key)); log.push(key);
      return x.reduce((n,i)=>n+actual(i),0);
    };
  }
  function tables(R) {return R.size?[[4,[...R.keys()]]]:[];}
  function primary(s,k,X,Y,R) {
    let work=bill();
    const family=tables(R);
    const m=pool(X,Y,family,work);
    const sum=Y.reduce((n,v,i)=>n+Math.abs(count(donor,X[i])-v),0);
    const rev=Y.reduce((n,v,i)=>n+Math.abs(31-count(donor,X[i])-v),0);
    if(!sum)m.unshift(donor);
    if(!rev)m.unshift(inverse);
    return {m,work};
  }
  const donor=[0,[],0,[],1],inverse=[0,[],1,[],0];
  function lookup(x){return x.join(',');}
  function select(candidates) {
    if(!candidates.length)return donor;
    return candidates.slice().sort((m,n)=>lookup(m)<lookup(n)?-1:lookup(m)>lookup(n)?1:0)[0];
  }
  function deploy(m,R,X,Y){
    const graph=build(m,R);
    const surface=fresh(graph);
    verify(surface.every((v,x)=>v===pred(m,x)));
    const obj=fit(surface,X,Y);
    return {m,head:obj.head,loss:obj.loss};
  }
  function quality(obj,R,truth,domain,cut=false){
    const g=build(obj.m,R),saved=JSON.stringify(g);
    const edge=g.nodes.at(-1)[1];
    if(cut)g.nodes.at(-1)[1]=g.zero;
    const surface=fresh(g);
    g.nodes.at(-1)[1]=edge;
    verify(JSON.stringify(g)===saved);
    const y=post(surface,obj.head);
    return {test:domain.reduce((n,x)=>n+Number(y[x]===truth[x]),0),
      all:y.reduce((n,z,x)=>n+Number(z===truth[x]),0)};
  }
  function study(seed,kind,train,blind=0) {
    const R=compose(uncouple(train.memory)),old=compose(train.memory);
    const ask=purchase(seed,kind);
    const X=deck(seed+533000,8),Y=X.map(ask);
    const start=primary(seed,kind,X,Y,R);
    let A=start.m,ops=0;
    const events=[];
    for(let i=0;i<8;i++){
      const offers=deck(seed+589000+107*i,24);
      let choice=blind, best=0, predictions=[];
      const panel=A.slice(0,256);
      for(let j=0;j<offers.length;j++){
        const z=panel.map(m=>count(m,offers[j]));
        ops+=z.length;
        let freq=new Array(32).fill(0);
        z.forEach(n=>freq[n]++);
        const gain=z.length*z.length-freq.reduce((a,c)=>a+c*c,0);
        if(gain>best || (!best&&j===choice)){
          best=gain;choice=j;predictions=z;
        }
      }
      const x=offers[choice];
      // Committed before the observation. No repeated recipient selected by truth.
      const before={size:A.length,choice,best,predictions};
      const y=ask(x);
      X.push(x);Y.push(y);
      ops+=A.length;
      A=A.filter(m=>count(m,x)===y);
      events.push({...before,after:A.length});
    }
    const m=select(A);
    const artifact=JSON.stringify(build(m,R));
    const later=deck(seed+623000,16);
    const ext=later.map(ask);
    X.push(...later);Y.push(...ext);
    verify(X.length===32&&Y.length===32);
    const arms={};
    const cold=[];
    const fixed=compose([[8,8],[8,14],[14,8],[14,14]]);
    const sameSpace=JSON.stringify([...fixed.keys()].sort())===JSON.stringify([...R.keys()].sort());
    for(let h of [16,32]){
      const U=X.slice(0,h),y=Y.slice(0,h);
      // Reset everything recipient-specific and query the exact signature
      // index on ALL rows, with the SAME reusable operator memory.
      const rebuilt=primary(seed,kind,U,y,R);
      const same=h===16?JSON.stringify(A)===JSON.stringify(rebuilt.m):null;
      const simple=sameSpace?rebuilt:primary(seed,kind,U,y,fixed);
      cold.push({same,size:rebuilt.m.length,work:rebuilt.work});
      const tied=primary(seed,kind,U,y,old);
      const item=deploy(m,R,U,y);
      const severed=build(m,R);
      severed.nodes.at(-1)[1]=severed.zero;
      const cut=fit(fresh(severed),U,y);
      verify(artifact===JSON.stringify(build(m,R)));
      arms[h]={live:item,cold:deploy(select(rebuilt.m),R,U,y),
        fixed:deploy(select(simple.m),fixed,U,y),prior:deploy(select(tied.m),old,U,y),donor:deploy(donor,R,U,y),
        cut:{m,head:cut.head,loss:cut.loss}};
    }
    const used=new Set(X.flat());
    const truth=Array.from({length:4096},(_,x)=>oracle(seed,kind)(x));
    const domain=truth.map((v,i)=>i).filter(x=>!used.has(x));
    for(let z of Object.values(arms))for(let [key,obj] of Object.entries(z)){
      Object.assign(obj,quality(obj,key==='prior'?old:key==='fixed'?fixed:R,truth,domain,key==='cut'));
    }
    return {seed,kind,Y,sameSpace,initial:start.m.length,work:start.work,cold,ops,events,test:domain.length,arms};
  }
  return {uncouple,study,oracle};
}
if(typeof module!=='undefined')module.exports=experiment;
