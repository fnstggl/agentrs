"use strict";
// Reproduce the positive single-integer SeedSequence, PCG64 and bounded
// uint32 draws of default_rng for the resampling panels in this study.
function bounded(seed,n){
  const mul=Math.imul;
  const shuffle=v=>(v^(v>>>16))>>>0;
  let key=0x43b0d7e5;
  const next=x=>{x^=key;key=mul(key,0x931e8875);return shuffle(mul(x,key))};
  const a=[next(seed),next(0),next(0),next(0)];
  for(let i=0;i<4;i++)for(let j=0;j<4;j++)if(i!==j)
    a[j]=shuffle(mul(0xca01f9dd,a[j])-mul(0x4973f715,next(a[i])));
  key=0x8b51f9dd;
  const u=Array.from({length:8},(_,i)=>{
    const x=a[i%4]^key;key=mul(key,0x58f38ded);return BigInt(shuffle(mul(x,key)));
  });
  const pair=j=>u[j]|(u[j+1]<<32n),wide=j=>pair(j+2)|(pair(j)<<64n);
  const mask=(1n<<128n)-1n,inc=((wide(4)<<1n)|1n)&mask;
  let state=(wide(0)+inc)&mask,spare=null;
  const step=()=>state=(state*47026247687942121848144207491837523525n+inc)&mask;
  step();
  function next32(){
    if(spare!==null){const s=spare;spare=null;return s}
    const t=step(),x=BigInt.asUintN(64,t^(t>>64n)),r=t>>122n;
    const b=BigInt.asUintN(64,(x>>r)|(x<<(64n-r)));
    spare=Number(b>>32n);return Number(b&4294967295n);
  }
  return ()=>{let v;do{v=next32()*n}while((v>>>0)<4294967296%n);return Math.floor(v/4294967296)};
}
function paired(seed,n){
  const r=bounded(seed,n),indices=Uint8Array.from({length:10000*n},r);
  return d=>{
    if(d.length!==n||!d.every(Number.isFinite))throw Error('data');
    const boot=new Float64Array(10000);
    for(let j=0;j<10000;j++){
      let v=0;
      for(let i=0;i<n;i++)v+=d[indices[j*n+i]];
      boot[j]=v/n;
    }
    boot.sort();
    function q(p){const v=9999*p,i=Math.floor(v);return boot[i]+(v-i)*(boot[i+1]-boot[i])}
    const sum=d.reduce((s,x)=>s+x,0),omit=(sum-Math.max(...d))/(n-1);
    return {mean:sum/n,lo:q(.025),hi:q(.975),omit,wins:d.filter(v=>v>0).length,pass:q(.025)>0&&omit>0};
  };
}
module.exports={bounded,paired};