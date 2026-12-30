"""Compose interval comparisons, union, adjacent suppression and an accumulator."""
from bookflow.compile import Emitter
from lab.graph import check

OLD=[[5]*16,[5]*16,0]


def validate(spec):
    a,b,mode=spec
    check(type(mode) is int and mode in (0,1))
    for path in (a,b):
        check(len(path)==16 and all(type(x) is int and 0<=x<12 for x in path))
        check(all(abs(i-j)<=1 for i,j in zip(path,path[1:])))


def build(spec):
    validate(spec)
    a,b,merge=spec
    e=Emitter()
    token=e.node('input')
    zero=e.literal(0)
    col=e.gather(token,[i//12 for i in range(193)])
    row=e.gather(token,[i%12 for i in range(193)])
    def covered(path):
        center=e.gather(col,[*path,12])
        index=e.add(e.node('affine',center,12,0),row)
        return e.gather(index,[int(abs(x-y)<=1 and x<12) for x in range(13) for y in range(12)])
    hit=covered(a)
    flag=e.choose(e.eq(hit,zero),covered(b),hit)
    signal=flag
    if merge:
        last=e.cell()
        signal=e.choose(e.eq(e.read(last),zero),flag,zero)
        e.write(last,flag)
    cell=e.cell()
    total=e.add(e.read(cell),signal)
    e.write(cell,total)
    return e.finish(total)


def normalize(rows):
    check(rows[0][0]==[192]*32 and rows[0][1] in (0,64))
    head=int(rows[0][1]==64)
    return [[w,64-v if head else v] for w,v in rows],head


def key(spec):
    validate(spec)
    a,b,m=spec
    return m,tuple(sum((1<<i) for i in range(12) if min(abs(x-i),abs(y-i))<=1) for x,y in zip(a,b))


def separate(left,right,n=32):
    _,x=key(left)
    _,y=key(right)
    for i,(u,v) in enumerate(zip(x,y)):
        if u!=v:
            return [12*i+(u^v).bit_length()-1]*n
    if left[2]!=right[2]:
        return [x[0].bit_length()-1]*n
    return None
