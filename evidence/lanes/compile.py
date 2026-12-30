"""Encode a reset as batch writes, clock commits and eight output requests."""
from lab.graph import check
from bookflow.compile import Emitter

SAVE=64
RESULT=65
SIZE=73


def encode(waves):
    check(2<=len(waves)<=4 and all(len(batch)==8 and
            all(type(t) is int and 0<=t<8 for t in batch) for batch in waves))
    return [u for batch in waves for u in
          [*(8*i+v for i,v in enumerate(batch)),SAVE]][:-1]+list(range(RESULT,SIZE))


def valid(graph):
    check(type(graph) is list and 1<=len(graph)<=4)
    for t,stage in enumerate(graph):
        check(len(stage)==4)
        check(all(type(v) is int for edge in stage for v in edge))
        check(sorted(i for a,b,d in stage for i in (a,b))==list(range(8)))
        check(all(d==0 or d==1 and t+1==len(graph) for a,b,d in stage))


def build(graph):
    valid(graph)
    e=Emitter()
    cmd=e.node('input')
    source=e.gather(cmd,[t%8 for t in range(SIZE)])
    one=e.literal(1)
    save=e.eq(cmd,e.literal(SAVE))
    current=[]
    for i in range(8):
        flag=e.gather(cmd,[int(t//8==i) for t in range(SIZE)])
        cell=e.cell()
        old=e.read(cell)
        e.write(cell,e.choose(e.eq(flag,one),source,old))
        current.append(old)
    # The local comparison LUT contains pairs of scalar priorities only.
    # A delayed decision is committed on a wave boundary. Every output
    # query of the next wave consults that same one-bit state.
    for stage in graph:
        later=[None]*8
        for i,j,lag in stage:
            a,b=current[i],current[j]
            address=e.add(e.node('affine',a,8,0),b)
            greater=e.gather(address,[int(t//8>t%8) for t in range(64)])
            if lag:
                cell=e.cell()
                known=e.read(cell)
                e.write(cell,e.choose(save,greater,known))
                greater=known
            branch=e.eq(one,greater)
            later[i]=e.choose(branch,b,a)
            later[j]=e.choose(branch,a,b)
        current=later
    answer=current[0]
    for i in range(1,8):
        answer=e.choose(e.eq(cmd,e.literal(RESULT+i)),current[i],answer)
    return e.finish(answer)
