"""The same two-write grammar with a single bounded quantizer after accumulation."""
from bookflow.compile import Emitter
from lab.graph import check


def weighted(terms,weights):
    check(1<=len(terms)<=12 and sum(weights)==120 and len(weights)==len(terms))
    e = Emitter()
    t = e.node('input')
    key = e.gather(t,[j//2 for j in range(21)])
    value = e.gather(t,[j%2 for j in range(21)])
    out = e.literal(0)
    for (r,m),w in zip(terms,weights):
        check(type(w) is int and 0<=w<=120)
        check(type(r) is int and 0<=r<64 and type(m) is int and 0<=m<1024)
        a,b = e.cell(-1),e.cell()
        addr,old = e.read(a),e.read(b)
        permit = e.eq(e.gather(key,[m>>j&1 for j in range(11)]),e.literal(1))
        p,q = e.eq(addr,e.literal(-1)),e.eq(addr,key)
        for j,(cell,x,v) in enumerate(((a,key,addr),(b,value,old))):
            vals = [x if r>>(j*3+i)&1 else v for i in range(3)]
            item = e.choose(p,vals[0],e.choose(q,vals[1],vals[2]))
            e.write(cell,e.choose(permit,item,v))
        out = e.add(out,e.node("affine",old,w,0))
    code = e.gather(out,[(j+10)//20 for j in range(121)])
    prog = e.finish(code)
    check(len(prog.ops)<=240 and len(prog.initial)<=24)
    return prog
