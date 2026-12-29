'use strict';
// Recover cross-setting structure without an observed global orientation.
// A frequency is a set of bits to combine by XOR. No generator imports.
const size=4096;
function walsh(a){
 for(let d=1;d<size;d*=2)for(let j=0;j<size;j+=2*d)for(let i=j;i<j+d;i++){
    const x=a[i],y=a[i+d];a[i]=x+y;a[i+d]=x-y;
 }
 return a;
}
function bit(m){
 m^=m>>8;m^=m>>4;m&=15;return 1-2*((0x6996>>m)&1);
}
function run(g,x){
 let z=0;for(const [m,w] of g)z+=w*bit(m&x);return z<0?-1:1;
}
function top(v,n){
 const ids=[];for(let i=0;i<size;i++){
   if(ids.length===n&&v[ids[n-1]]>=v[i])continue;
   ids.push(i);if(ids.length>n)ids.splice(n-1,1);
   let k=ids.length-1;
   while(k&&v[ids[k-1]]<v[i]){ids[k]=ids[k-1];k--}
   ids[k]=i;
 }
 return ids;
}
function learn(history){
 const pairs=[];
 for(const rows of history)for(const [i,[x,y]] of rows.entries())for(let j=0;j<i;j++){
    const [u,v]=rows[j];if(x!==u)pairs.push([x,u,Math.tanh(y)*Math.tanh(v)]);
 }
 const raw=new Float64Array(size);
 for(const [x,u,w] of pairs)raw[x^u]+=w;
 const spectrum=walsh(raw),seeds=top(spectrum,8);
 // Strong elementary control: the best single parity by agreement.
 const single=[[seeds[0],1]],scale=Math.sqrt(pairs.reduce((s,[,,w])=>s+w*w,0));
 function expand(fn){
   const z=new Float64Array(size);
   for(const [x,u,w] of pairs){z[x]+=w*fn(u);z[u]+=w*fn(x)}
   walsh(z);const t=new Float64Array(size);for(let j=0;j<size;j++)t[j]=Math.abs(z[j]);const pick=top(t,32);
   const gate=Math.max(4.4*Math.SQRT2*scale,.18*t[pick[0]]);
   return pick.filter((m,i)=>i===0||t[m]>gate).map(m=>[m,z[m]]);
 }
 const map=new WeakMap();
 function evaluate(rule){
    if(!map.has(rule)){
      const a=new Int8Array(size);
      for(const rows of history)for(const [x] of rows)if(!a[x]){
        let v=0;for(let j=0;j<rule.length;j++)v+=rule[j][1]*bit(rule[j][0]&x);
        a[x]=v<0?-1:1;
      }
      map.set(rule,x=>a[x]);
    }
    return map.get(rule);
 }
 function score(g){
   let v=0;const fn=evaluate(g);for(const [x,u,w] of pairs)v+=w*fn(x)*fn(u);
   return v-1.4*g.length;
 }
 let best=single,peak=score(best),once=single,first=peak;
 for(const k of seeds){
   let g=[[k,1]];
   for(let i=0;i<4;i++){
     const prev=g;
     g=expand(evaluate(prev));
     const v=score(g);
     if(i===0&&v>first){once=g;first=v}
     if(v>peak){best=g;peak=v}
   }
 }
 return {best,once,single};
}
module.exports={learn,run,bit,walsh};
