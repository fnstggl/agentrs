// Exact population check for a correctly recovered agreement circuit.
// Run with node influence.js. No dataset, network or external packages.
function checkInfluence(k) {
  if (![2,3].includes(k)) throw Error('structural strata only')
  const n = 1 << (5*k+5)
  const cells = Object.fromEntries(['intact','tap','module','flip','pixel','sham','restore'].map(a => [a,[[0,0],[0,0]]]))
  function bit(x,j) { return (x >>> j) & 1 }
  function group(x,start,first=start) {
    let count=bit(x,first)
    for(let j=1;j<5;j++) count+=bit(x,start+j)
    return Number(count>=3)
  }
  let changed=0, observed=0
  for(let x=0;x<n;x++) {
    const a=group(x,0), b=group(x,5), c=k===3 ? group(x,10) : b
    const d=group(x,0,k*5)
    function agree(v) { return Number(v===b && b===c) }
    const y=agree(a)
    if(d!==a) changed++
    if(d!==a && b===c) observed++
    const v={intact:y,tap:agree(d),module:agree(group(x,5*k)),flip:agree(a^1),
             pixel:bit(x,0),sham:Number(c===b && b===a),restore:agree(group(x,0))}
    for(const key in v) cells[key][v[key]][y]++
  }
  const arms={}
  for(const [key,counts] of Object.entries(cells)) {
    const head=counts.map(([u,v])=>Number(v>u))
    const correct=counts.reduce((t,r,i)=>t+r[head[i]],0)
    arms[key]={counts,head,correct,accuracy:correct/n}
  }
  const base=1-2**(1-k)
  if (changed*16!==3*n || observed!==n-arms.tap.correct ||
      arms.tap.accuracy!==1-(3/16)*2**(2-k) ||
      arms.pixel.accuracy!==base || arms.module.accuracy!==base ||
      ['intact','sham','restore'].some(a=>arms[a].correct!==n))
    throw Error('population check failed')
  return {k,assignments:n,changed,observed,arms}
}
console.log(JSON.stringify([2,3].map(checkInfluence),null,2))
