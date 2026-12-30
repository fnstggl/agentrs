"use strict";
// The learner sees rectangular complete prior responses and an initially
// empty, anonymous recipient. No input identities, numeric order or calendar API.
function induce(){
  const id=x=>JSON.stringify(x);
  const unique=xs=>Array.from(new Map(xs.map(x=>[id(x),x])).values());
  const pattern=r=>r.map(z=>r.indexOf(z));
  const act=(p,r)=>r.map(x=>p[x]);
  const compose=(p,q)=>q.map(x=>p[x]);
  function learn(prior,cap=512){
    if(!prior.length||!prior[0].length)throw Error("empty");
    let rows=unique(prior);
    let height=rows.length,width=rows[0].length;
    let alphabet=Array.from(new Set(rows.flat())).sort((a,b)=>a-b);
    if(rows.some(r=>r.length!==width)||alphabet.some((x,i)=>x!==i))
      throw Error("require complete finite response symbols");
    const groups=new Map();
    for(const r of rows){
      const k=id(pattern(r));
      if(!groups.has(k))groups.set(k,[]);
      groups.get(k).push(r);
    }
    const bases=[],edges=[];
    for(const cluster of groups.values()){
      const b=cluster[0];
      bases.push(b);
      for(const other of cluster.slice(1)){
        if(new Set(b).size!==alphabet.length)continue;
        const p=alphabet.map(z=>other[b.indexOf(z)]);
        if(new Set(p).size!==p.length||id(act(p,b))!==id(other))throw Error("invalid correspondence");
        edges.push({reference:prior.indexOf(b),other:prior.indexOf(other),image:p});
      }
    }
    const transforms=[alphabet];
    const known=new Set([id(alphabet)]);
    const paths=[[]];
    let joins=0;
    for(let i=0;i<transforms.length;i++)for(let [j,edge] of edges.entries()){
      const p=compose(edge.image,transforms[i]);
      joins++;
      if(known.has(id(p)))continue;
      if(transforms.length>=cap)throw Error("unresolved closure");
      known.add(id(p));transforms.push(p);paths.push(paths[i].concat(j));
    }
    // Preserve novel shapes with partial alphabets as their own bases.
    for(const r of rows)if(!bases.some(b=>transforms.some(p=>id(act(p,b))===id(r))))bases.push(r);
    const pool=[];
    const used=new Set();
    for(const [s,b] of bases.entries())for(const [p,q] of transforms.entries()){
      const row=act(q,b);
      if(!used.has(id(row))){
        used.add(id(row));
        pool.push({s,p,row,copy:rows.some(r=>id(row)===id(r))});
      }
    }
    return {width,height,alphabet,bases,edges,transforms,paths,pool,joins};
  }
  function choices(pool,paid){
    return pool.filter(({row})=>paid.every(([i,y])=>row[i]===y));
  }
  function plan(options,paid,fee){
    if(!options.length)return {action:"reopen"};
    if(options.length===1)return {action:"stop"};
    const values=options[0].row.map((_,j)=>{
      if(paid.some(([k])=>j===k))return -1;
      let n=options.length;
      const c=new Map();
      for(const x of options)c.set(x.row[j],1+(c.get(x.row[j])||0));
      return 1-Array.from(c.values()).reduce((s,a)=>s+(a/n)**2,0)-fee;
    });
    const j=values.indexOf(Math.max(...values));
    return values[j]<=0?{action:"stop",values}:{action:"buy",j,values,forecast:options.map(x=>x.row[j])};
  }
  function investigate(model,observe,limit=8,fee=.01){
    const paid=[],events=[];
    let pool=model.pool.slice();
    while(paid.length<limit){
      const offer=plan(pool,paid,fee);
      events.push(offer);
      if(offer.action!=="buy")break;
      const y=observe(offer.j);
      paid.push([offer.j,y]);
      pool=choices(pool,[[offer.j,y]]);
    }
    return {events,paid,survivors:pool.length,choice:pool.length===1?pool[0]:null};
  }
  function exportGraph(model,bind,mode="live"){
    if(!bind.length||bind.some(x=>!x))throw Error("unresolved recipient");
    // First event addresses an anonymous recipient. Each following independent
    // two-event request restarts from the zero state. Only score the second.
    const nodes=[],add=(...a)=>nodes.push(a)-1;
    const input=add("input"),zero=add("constant",0);
    const n=Math.max(bind.length,model.width);
    const field=k=>add("gather",input,Array.from({length:n},(_,i)=>bind[i]?.[k]??0));
    const s=field("s"),p=field("p"),oldS=add("read",0),oldP=add("read",1);
    add("write",0,s);add("write",1,p);
    const width=model.width,dim=model.alphabet.length;
    const col=add("gather",input,Array.from({length:n},(_,i)=>i<width?i:0));
    const ix=add("combine",add("affine",mode==="cut_shape"?zero:oldS,width,0),col);
    const value=add("gather",ix,model.bases.flat());
    if(mode==="sham")add("combine",value,zero);
    const j=add("combine",add("affine",mode==="cut_map"?zero:oldP,dim,0),value);
    const out=add("gather",j,model.transforms.flat());
    return {initial:[0,0],nodes,out};
  }
  return {learn,choices,plan,investigate,exportGraph};
}
if(typeof module!=="undefined"&&module.exports)module.exports=induce;
