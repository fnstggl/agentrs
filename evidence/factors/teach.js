'use strict';
const {Frontier}=require('../latent_lab/frontier'),{design}=require('../latent_lab/compete');
const {run}=require('../latent_lab/grow'),{factors}=require('./extract');
function identify(initial,ask,passive=null){
 const F=new Frontier(6,6),seen=new Set(),log=[];
 const bill={steps:0,discarded:0};
 for(const [w] of initial)seen.add(w);
 F.add(initial);
 for(let j=0;;j++){
  const status=F.advance(200000,16),P=F.programs(32);
  const known=status==='complete'&&F.live.length===1&&!F.live[0].edges.includes(-1);
  if((!passive&&known)||j===(passive?passive.length:24)||!P.length)
   return {status,work:F.work,bill,log,g:known?P[0]:null,learned:known?factors(P[0]):[]};
  const w=passive?passive[j]:design(P,F.rows,seen,{forced:false},bill).w;
  if(seen.has(w)||w.length!==12)throw Error('word');
  const before=P.map(g=>run(g,w).bits);
  const y=ask(w,JSON.stringify({w,before}));
  F.add([[w,y]]);seen.add(w);
  log.push({w,before,y});
 }
}
module.exports={identify};
