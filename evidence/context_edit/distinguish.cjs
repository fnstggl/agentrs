// A final switch may use its previous comparison. Packed masks are
// compiler metadata, never a lookup table in the deployed graph.
const n = 8, size = 1 << n
const bit = i => 1n << BigInt(i)
const input = Array.from({length:n}, (_, j) => {
  let m = 0n
  for (let t=0; t<size; t++) if (t & (1<<j)) m |= bit(t)
  return m
})
function valid(g) {
  if (!Array.isArray(g) || !g.length || g.length>4) throw Error('depth')
  for(let layer=0;layer<g.length;layer++) {
    let used=0
    if(g[layer].length!==4) throw Error('width')
    for(const edge of g[layer]) {
      if(edge.length!==3) throw Error('arity')
      const [a,b,d]=edge
      if(d!==0 && !(layer===g.length-1 && d===1)) throw Error('timing')
      for (const i of [a,b]) {
        if(!Number.isInteger(i) || i<0 || i>=n || used&(1<<i)) throw Error('lane')
        used|=1<<i
      }
    }
  }
}
function inputs(w) {
  if (!Array.isArray(w) || w.length!==n ||
      w.some(x=>!Number.isInteger(x)||x<0||x>7)) throw Error('priority')
}
function compile(g) {
  valid(g)
  let u=input.slice(), columns=[], open=[]
  for(let t=0;t<g.length;t++) {
    const v=[]
    for (const [a,b,lag] of g[t]) {
      const x=u[a], y=u[b], test=x & ~y
      v[a]=x&y
      v[b]=x|y
      if(t===g.length-1) {
        open[a]=[b,x,y,test]
        open[b]=[a,y,x,test]
        for (const i of [a,b]) {
          // A constant past never swaps, even in the presence of ties.
          const base=lag?u[i]:v[i], trigger=lag?test:0n
          columns[i]=[base,trigger,trigger?u[i===a?b:a]:0n]
        }
      }
    }
    u=v
  }
  return {columns,open}
}
const key = columns => columns.map(e=>e.map(x=>x.toString(16)).join('/')).join(';')
function cuts(row) {
  inputs(row)
  const masks=[]
  for(let t=1;t<n;t++) {
    let x=0
    for(let j=0;j<n;j++) if(row[j]>=t) x|=1<<j
    masks.push(bit(x))
  }
  return masks
}
function predict(c, waves) {
  if(waves.length<2 || waves.length>4) throw Error('duration')
  const previous=cuts(waves.at(-2)), current=cuts(waves.at(-1))
  return c.columns.map(([a,d,b])=>{
    const mask=previous.some(p=>p&d)?b:a
    return current.reduce((count,z)=>count+Number(Boolean(z&mask)),0)
  })
}
function decode(z) {
  if(!z) throw Error('empty witness')
  let addr=0
  while((z&1n)===0n){ addr++; z>>=1n }
  return input.map((_,i)=>(addr>>i)&1)
}
// Every field inequality has a two-wave binary witness. In particular
// a trigger can only be nonempty if the two current functions differ.
function *witnesses(f,g) {
  for(let i=0;i<n;i++) {
    const [a,d,b]=f.columns[i], [x,h,y]=g.columns[i]
    if(a!==x) yield [Array(n).fill(0),decode(a^x)]
    else if(d!==h) {
      if(d & ~h) yield [decode(d & ~h),decode(a^b)]
      if(h & ~d) yield [decode(h & ~d),decode(x^y)]
    } else if(b!==y) yield [decode(d),decode(b^y)]
  }
}
function separate(f,g) {return witnesses(f,g).next().value || null}
module.exports={valid,compile,key,predict,witnesses,separate}
