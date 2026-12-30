"""D01 expansion from positive requirements and a consumption dependency."""
from .graph import Program,check


def emit(need,spend,op='intact'):
    check(op in ('intact','cut','sham'))
    check(len(need)==5 and all(1<=len(t)<=4 and len(set(t))==len(t)
          and all(type(v) is int and 0<=v<8 for v in t) for t in need))
    nodes=[]
    def n(*args):
        nodes.append(list(args))
        return len(nodes)-1
    def choose(a,b,c):
        return n('select',n('compare',a,one),b,c)
    x=n('input')
    zero=n('constant',0)
    one=n('constant',1)
    cells=[n('read',j) for j in range(8)]
    future=[]
    for j,z in enumerate(cells):
        # Unary decoding of incoming stock, never a response table.
        bit=[((a if a<256 else max(0,a-261))>>j)&1 for a in range(517)]
        add=n('gather',x,bit)
        future.append(choose(add,one,z))
    output=zero
    for i,req in enumerate(need):
        ok=one
        for k,v in enumerate(req):
            if op!='intact' and k==2:
                arg=n('read',req[0] if op=='cut' else v)
            else:
                arg=cells[v]
            ok=choose(arg,ok,zero)
        event=n('compare',x,n('constant',256+i))
        hit=n('select',event,ok,zero)
        output=n('combine',output,hit)
        if spend:
            for v in req:
                future[v]=choose(hit,zero,future[v])
    for j,f in enumerate(future):
        n('write',j,f)
    return Program(dict(initial=[0]*8,nodes=nodes,out=output)).dump()
