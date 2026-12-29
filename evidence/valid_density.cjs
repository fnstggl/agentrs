'use strict';
// An outside reader of the old fixed graph likelihood. Keep within-graph
// fits unchanged. The new factor cancels only within the same graph.
const D=require('./orientation.cjs'),G=require('./polarity_graph.cjs'),E=require('./motif_engine.cjs');
function read(h,p,offers,answers){
 const X=p.X.concat(offers),Y=p.y.concat(answers);
 if(p.X.length!==8||p.y.length!==8||answers.length!==offers.length)throw Error('length');
 const bank=G.compile({...h.base,p:{X:p.X,offers}},h.rule);
 const d=D.select(bank,X.map((_,i)=>i),Y,X);
 const scales=bank.map(m=>Math.sqrt((.016+E.affine(m.variants[0].slice(0,8),p.y).err)/11));
 const old=d.fits.map((f,i)=>f.score+Math.log(bank[i].graph.site?.85/3:.15));
 const proper=old.map((v,i)=>v-offers.length*Math.log(scales[i]));
 const index=x=>x.indexOf(Math.max(...x));
 const peak=Math.max(...proper),w=proper.map(v=>Math.exp(v-peak)),sum=w.reduce((s,x)=>s+x,0);
 return {fits:d.fits,bank,scales,old,proper,previous:index(old),corrected:index(proper),weights:w.map(t=>t/sum),before:d.weights};
}
module.exports={read};
