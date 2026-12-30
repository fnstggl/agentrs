'use strict';
const {train}=require('./latent');
const {random,perm,stream}=require('./host');
const alphabets=[
 ['x','\u0300','\u200d','\u{1f3c3}','\u{1f1eb}','z'],
 ['B','8','\u00b7',"'",'\u0308','-']
];
function practice(){
 const sets=[];
 for(let k=0;k<2;k++){
  const s=new Intl.Segmenter('en',{granularity:k?'word':'grapheme'});
  for(let i=0;i<12;i++){
   const r=random(15481+i*711+k*503),p=perm(r);
   const rows=[];
   for(let j=0;j<32;j++){
    const w=stream(r,12);
    let text='',y='';
    for(let x of w){
     const start=text.length;
     text+=alphabets[k][p[x]];
     y+=+(s.segment(text).containing(start).index===start);
    }
    rows.push([w,y]);
   }
   sets.push(rows);
  }
 }
 return {sets,model:train(sets)};
}
module.exports={practice};
