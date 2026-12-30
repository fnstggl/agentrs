import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';

function transport(pilot,fixture) {
  const A=[0,1,2,3], raw=A.map(()=>A.slice()), J=JSON.stringify;
  function check(b,tag) { if(!b) throw Error(tag); }
  function perm(s) {
    return s.length ? s.flatMap(x=>perm(s.filter(y=>x!==y)).map(r=>[x,...r])) : [[]];
  }
  const P=perm(A);
  // p maps old to new display names. Normalize effect names by row zero.
  function rename(t,p) {
    const r=A.map(x=>A.map(y=>t[p.indexOf(x)][p.indexOf(y)]));
    return r.map(row=>row.map(v=>r[0].indexOf(v)));
  }
  const unique=ts=>[...new Map(ts.map(t=>[J(t),t])).values()].sort((a,b)=>J(a)<J(b)?-1:1);
  const orbit=t=>unique(P.map(p=>rename(t,p)));
  const cycles=unique(P.map(o=>rename(A.map(i=>A.map(j=>
    (o.indexOf(j)-o.indexOf(i)+4)%4)),A)));
  check(cycles.length===3,'cycle count');
  const mapData=(d,p)=>d.map(([w,y])=>[w,y.map(x=>p[x])]);
  function majority(xs,def) {
    if(!xs.length)return def;
    const count=new Map();
    for(const a of xs)count.set(a,(count.get(a)||0)+1);
    let best=def,n=0;
    for(const [a,v] of count)if(v>n){best=a;n=v;}
    return best;
  }
  function calibrate(ts,d) {
    let best=Infinity, selected;
    for(const t of [raw,...ts]) {
      const cols=A.map(()=>[]);
      for(const [w,y] of d)w.forEach((a,k)=>cols[a].push(t[y[k]][y[k+1]]));
      let cost=0;
      for(const col of cols) {
        const pred=majority(col,0);
        cost+=col.filter(x=>x!==pred).length;
      }
      if(cost<best){best=cost;selected=t;}
    }
    return selected;
  }
  // Prefix constraints. A transition already assigned must recursively
  // coalesce its two destination histories, including their observations.
  function solve(d,t) {
    const tree=[new Map()];
    for(const [w,y] of d) {
      let i=0;
      w.forEach((a,k)=>{
        const e=t[y[k]][y[k+1]];
        if(!tree[i].has(a)){tree[i].set(a,[tree.length,e]);tree.push(new Map());}
        const [q,b]=tree[i].get(a);
        check(e===b,'inconsistent prefix');
        i=q;
      });
    }
    const empty=()=>A.map(()=>-1);
    let nodes=0,rejects=0;
    function add(g,o,todo,i,u) {
      for(const [a,[v,e]] of tree[u]){
        if(o[i][a]>=0&&o[i][a]!==e)return false;
        o[i][a]=e;
        if(!tree[v].size)continue;
        if(g[i][a]<0){
          const b=i*4+a;
          todo.set(b,[...(todo.get(b)||[]),v]);
        } else if(!add(g,o,todo,g[i][a],v))return false;
      }
      return true;
    }
    function search(g,o,todo,cap) {
      if(nodes>=1800)return;
      nodes++;
      if(!todo.size)return [g,o];
      let chosen,priority=Infinity;
      for(const [b,wait] of todo){
        const need=new Map();
        for(const i of wait)for(const [a,[,e]] of tree[i]){
          if(need.has(a)&&need.get(a)!==e){rejects++;return;}
          need.set(a,e);
        }
        const opts=[];
        o.forEach((row,j)=>{
          let match=0;
          for(const [a,e] of need) {
            if(row[a]===e)match++;
            else if(row[a]!==-1)return;
          }
          opts.push([j,match]);
        });
        if(g.length<cap)opts.push([g.length,-1]);
        if(!opts.length){rejects++;return;}
        const p=opts.length*10000-need.size*100-wait.length;
        if(p<priority){priority=p;chosen=[b,opts,wait];}
      }
      const [b,opts,wait]=chosen;
      for(const [j] of opts.sort((a,b)=>b[1]-a[1])){
        if(nodes>=1800)return;
        const G=g.map(r=>r.slice()), O=o.map(r=>r.slice()), Q=new Map(todo);
        Q.delete(b);
        G[b>>2][b%4]=j;
        if(G.length===j){G.push(empty());O.push(empty());}
        if(!wait.every(u=>add(G,O,Q,j,u))){rejects++;continue;}
        const r=search(G,O,Q,cap);
        if(r)return r;
      }
    }
    const g=[empty()],o=[empty()],q=new Map();
    check(add(g,o,q,0,0),'bad root');
    let model;
    for(let cap=1;cap<=8&&!model&&nodes<1800;cap++)model=search(g,o,q,cap);
    if(!model)return {graph:raw,nodes,rejects,modes:0};
    const [links,obs]=model;
    const fill=(m,s,a,x)=>m[s][a]>=0?m[s][a]:majority(m.map(r=>r[a]).filter(v=>v>=0),x);
    const states=[[0,d[0][1][0]]], graph=[];
    for(const [s,x] of states)graph.push(A.map(a=>{
      const j=fill(links,s,a,s), y=t[x].indexOf(fill(obs,s,a,0));
      check(y>=0,'irreversible table');
      let idx=states.findIndex(([u,v])=>u===j&&v===y);
      if(idx<0){idx=states.length;states.push([j,y]);}
      return idx;
    }));
    return {graph,nodes,rejects,modes:links.length};
  }
  function refit(graph,d) {
    const votes=graph.map(()=>[]);
    for(const [w,y] of d){
      let s=0;
      votes[0].push(y[0]);
      w.forEach((a,k)=>{s=graph[s][a];votes[s].push(y[k+1]);});
    }
    return votes.map(xs=>majority(xs,d[0][1][0]));
  }
  function predict(graph,labels,w){
    let s=0;
    return w.map(a=>labels[s=graph[s][a]]);
  }
  const devices=[
    ...fixture.map(r=>[709,r.seed,r.kind,r.codes.prior,r.data.slice(0,16)]),
    ...pilot.map(r=>[r.history,r.seed,r.kind,r.info.table,r.live.data])];
  check(devices.length===15&&new Set(devices.map(([h,,k])=>h+'/'+k)).size===15,'panel');
  const out=[];
  for(const [history,seed,kind,prior,data] of devices){
    check(data.length===16&&data.every(([w,y],k)=>w.length===(k<8?6:10)
      &&y.length===w.length+1&&y[0]===data[0][1][0]
      &&[...w,...y].every(x=>A.includes(x))),'schema');
    const models=[],encs=[],cells=[],invariance={};
    for(const p of P) {
      const train=mapData(data.slice(0,8),p);
      const order=[...new Set([...train.flatMap(z=>z[1]),...A])];
      const canon=A.map(i=>order.indexOf(i));
      const d=mapData(train,canon);
      const unchanged=rename(prior,canon);
      const transported=rename(rename(prior,p),canon);
      const choices=orbit(unchanged);
      const arms={literal:raw,blind:unchanged,assisted:transported,
        adapted:calibrate(choices,d),cold:calibrate(cycles,d)};
      const fit={};
      for(const [name,t] of Object.entries(arms)){
        const M=solve(d,t);
        const labels=refit(M.graph,d);
        if(M.modes)for(const [w,y] of d)check(J(predict(M.graph,labels,w))===J(y.slice(1)),'fit');
        // No held-out actions or responses passed to the solver or readout.
        const id=J({...M,labels,t});
        if(!encs.includes(id)){encs.push(id);models.push(JSON.parse(id));}
        fit[name]=encs.indexOf(id);
      }
      const results={};
      for(const [name,index] of Object.entries(fit)){
        const {graph,labels}=models[index];
        let final=0,steps=0,exact=0;
        const predictions=[];
        for(const [w,y] of data.slice(8)){
          const z=predict(graph,labels,w).map(v=>p.indexOf(order[v]));
          predictions.push(z);
          const hits=z.filter((v,j)=>v===y[j+1]).length;
          final+=Number(z[9]===y[10]);steps+=hits;exact+=Number(hits===10);
        }
        if(name==='assisted'||name==='literal'){
          if(!invariance[name])invariance[name]=J(predictions);
          check(invariance[name]===J(predictions),'invariance');
        }
        results[name]=[index,final,steps,exact];
      }
      cells.push({permutation:p.join(''),same:J(unchanged)===J(transported),results});
    }
    out.push({history,seed,kind,models,cells});
  }
  return out;
}

function verify(rows,pilot,fixture) {
  const equal=(x,y)=>{if(JSON.stringify(x)!==JSON.stringify(y))throw Error("mismatch");};
  equal(rows.length,15);
  let counts=0;
  for(const r of rows) {
    const f=r.history===709,record=(f?fixture:pilot).find(z=>z.seed===r.seed&&z.kind===r.kind);
    const data=f?record.data:record.live.data;
    const visible=[...new Set(data.slice(0,8).flatMap(a=>a[1]))];
    equal(new Set(r.cells.map(c=>c.permutation)).size,24);
    equal(r.cells.filter(c=>c.same).length,8);
    for(const c of r.cells){
      const p=Array.from(c.permutation,Number);
      equal([...p].sort(),[0,1,2,3]);
      const order=[...new Set([...visible.map(x=>p[x]),0,1,2,3])];
      equal(c.results.adapted,c.results.cold);
      for(const [arm,[index,f,s,e]] of Object.entries(c.results)){
        const m=r.models[index];
        equal(m.nodes<=1800&&m.modes<=8&&m.graph.length<=32,true);
        const label=m.labels.map(x=>p.indexOf(order[x]));
        let last=0,steps=0,exact=0;
        for(let i=0;i<16;i++){
          const [w,y]=data[i];
          let state=0,errors=0;
          for(let k=0;k<w.length;k++){
            state=m.graph[state][w[k]];
            errors+=+(label[state]!==y[k+1]);
          }
          if(i<8){if(m.modes)equal(errors,0);continue;}
          last+=+(label[state]===y.at(-1));
          steps+=10-errors;
          exact+=+(errors===0);
        }
        equal([last,steps,exact],[f,s,e]);
        counts++;
      }
    }
  }
  return counts;
}

const aggregate=out=>{
let rows=[]
for(let kind of [...new Set(out.map(x=>x.kind))])for(let same of [true,false]){
let accum={},n=0,diffs=0
for(let r of out)if(r.kind===kind)for(let c of r.cells)if(c.same===same){
 n++;diffs+=+(c.results.adapted[0]!==c.results.cold[0]);
 for(let [a,[i,f,s,e]] of Object.entries(c.results)){let z=accum[a]??=[0,0,0,0];z[0]+=f;z[1]+=s;z[2]+=e;z[3]+=+(r.models[i].modes===0)}
}
rows.push({kind,same,n,diffs,...accum})
}
return rows};
const read = name => gunzipSync(Buffer.from(
  readFileSync(new URL(name+'.gz.b64',import.meta.url),'ascii'),'base64'
)).toString('utf8').trim().split('\n').map(line=>JSON.parse(line));
const pilot=read("meter_pilot02"),fixture=read("meter_fixture");
const rows=transport(pilot,fixture);
console.log(JSON.stringify({checks:verify(rows,pilot,fixture),summary:aggregate(rows),rows}));
