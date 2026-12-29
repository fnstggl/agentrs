'use strict';
// The primary records did not keep the common-28 fit for the swapped
// replies. Rebuild both choices from logged purchase IDs and verify all
// saved four-purchase and common-fit grades before supplying this contrast.
const H=require('./end_host.cjs'),J=require('./polarity_host.cjs'),C=require('./density.cjs'),
 D=require('./orientation.cjs'),P=require('./prior.cjs'),E=require('./end_action.cjs'),
 A=require('./internal_panel.cjs'),assert=require('node:assert/strict');
function play(h,row){
 require('./hinge.cjs').install();
 assert.equal(h.id,row.id);
 const {p,cases}=H.family(h.id,J.stream(h.id)),out={id:h.id};
 for(const [i,name] of ['related','foreign'].entries()){
    const w=cases[i],v=row[name].end,actions=v[6].map((index,t)=>E.settings(p,t,h.id)[index]);
    const y=actions.map(w.instrument()),bad=actions.map(cases[i+2].instrument());
    assert.deepEqual(v[11].map(z=>z[4]),y);
    const select=u=>{const m=C.read(h,p,actions,u);return m.bank[m.corrected].graph};
    const g=select(y),other=select(bad);
    assert.deepEqual([g.tree,g.site],v[10]);
    const score=(q,x,y)=>P.avg(D.cold(q,p.X.concat(x),p.y.concat(y),w.query).soft.map((z,j)=>(z-w.truth[j])**2));
    const common=q=>score(q,p.offers.slice(4),w.replies.slice(4));
    assert.equal(score(g,actions,y),v[1]);assert.equal(score(other,actions,y),v[7]);assert.equal(common(g),v[3]);
    assert.equal(score(select(y),actions,y),v[1]);
    out[name]=common(other);
 }
 return out;
}
module.exports={play};
