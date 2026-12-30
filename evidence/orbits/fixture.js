"use strict";
function fixture(induce){
  const L=induce();
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const assert=(p,t)=>{if(!p)throw Error(t)};
  const perm=[4,1,6,3,0,2,5], cols=[10,4,2,11,1,6,0,8,9,5,3,7];
  const date=(year,c)=>perm[new Date(Date.UTC(year,cols[c],1)).getUTCDay()];
  const prior=Array.from({length:9},(_,i)=>cols.map((_,c)=>date(2011+i,c)));
  const model=L.learn(prior);
  const many=L.learn([...prior,...Array(96).fill(prior[0])]);
  assert(same(model.pool,many.pool),"duplicate belief");
  // Strong static competitor selects a minimum separating set before
  // seeing recipient observations. Only the prior is used for this choice.
  const separates=(pool,pair)=>new Set(pool.map(x=>JSON.stringify(pair.map(k=>x.row[k])))).size===pool.length;
  let fixed=null;
  for(let width=1;width<=cols.length&&!fixed;width++){
    const search=(s,a)=>{
      if(a.length===width){
        if(separates(model.pool,a))fixed=a;
        return;
      }
      for(let i=s;i<cols.length&&!fixed;i++)search(i+1,a.concat(i));
    };
    search(0,[]);
  }
  const records=[];
  for(let row=0;row<28;row++){
    // Scramble the ordering. No date or input identifiers pass into induction.
    const year=2020+(row*11+3)%28;
    const asked=[];
    const trace=L.investigate(model,c=>{
      assert(!asked.includes(c),"duplicate query");
      asked.push(c);return date(year,c);
    });
    const selected=fixed.map(c=>[c,date(year,c)]);
    const frozen=L.choices(model.pool,selected);
    assert(frozen.length<=1,"non-separating fixed set");
    const copy=prior.map((r,i)=>[trace.paid.filter(([k,y])=>r[k]!==y).length,i]);
    copy.sort((a,b)=>a[0]-b[0]);
    const direct=prior[copy[0][1]];
    const cold=L.choices(L.learn(prior.slice().reverse()).pool,trace.paid.slice().reverse());
    records.push({row,year,trace,fixed:selected,staticChoice:frozen[0]?.row??null,
                  direct,cold:cold.length===1?cold[0].row:null});
  }
  // Commit every predicted row before constructing any full recipient row.
  const complete=records.every(r=>r.trace.choice);
  const graphs={};
  if(complete)for(let m of ["live","cut_shape","cut_map","sham","restore"])
    graphs[m]=L.exportGraph(model,records.map(r=>r.trace.choice),m);
  assert(same(graphs.live,graphs.restore),"restore");
  const vm=(g,row,c)=>{
    let mem=g.initial.slice(),last;
    for(let x of [row,c]){
      const next=mem.slice(),v=[];
      for(let [k,a,b,d] of g.nodes){
        let t;
        if(k==="input")t=x;
        else if(k==="read")t=mem[a];
        else if(k==="constant")t=a;
        else if(k==="write")next[a]=v[b];
        else if(k==="combine")t=v[a]+v[b];
        else if(k==="affine")t=v[a]*b+d;
        else if(k==="gather")t=b[v[a]];
        else throw Error("op");
        if(k!=="write")assert(Number.isInteger(t),"invalid VM result");
        v.push(t);
      }
      mem=next;
      last=v[g.out];
    }
    return last;
  };
  const counter={};
  function account(k,test){counter[k]=(counter[k]||0)+Number(test)}
  for(let r of records){
    const truth=cols.map((_,i)=>date(r.year,i));
    r.truth=truth;
    const absent=!prior.some(p=>same(p,truth));
    account("unseenRows",absent);
    account("complete",same(truth,r.trace.choice?.row));
    account("staticComplete",same(truth,r.staticChoice));
    account("coldComplete",same(truth,r.cold));
    for(let [i,t] of truth.entries()){
      const purchased=r.trace.paid.some(([j])=>i===j);
      const regular=r.fixed.some(([j])=>i===j);
      if(!regular){
        account("staticQueries",1);
        account("staticHits",r.staticChoice?.[i]===t);
      }
      if(purchased)continue;
      account("held",1);
      if(absent){
        account("novelHeld",1);
        account("novelHits",r.trace.choice?.row[i]===t);
        account("copyNovel",r.direct[i]===t);
      }
      account("copy",r.direct[i]===t);
      account("cold",r.cold?.[i]===t);
      for(let [m,g] of Object.entries(graphs)){
        const v=vm(g,r.row,i);
        if(m==="live")assert(v===r.trace.choice.row[i],"bad compiler");
        account(m,v===t);
      }
    }
  }
  return {counter,fixed,paid:records.reduce((a,r)=>a+r.trace.paid.length,0),
          staticPaid:records.length*fixed.length,prior,model,records,graphs};
}
if(typeof module!=="undefined"&&module.exports){
  module.exports=fixture;
  if(require.main===module)console.log(JSON.stringify(fixture(require("./induce.js"))));
}
