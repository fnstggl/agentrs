"""Private development host. No solver or graph imports."""
from random import Random

BASE=tuple(tuple((i+d)%8 for i in range(8)) for d in (1,3,5))
INSTALL=('plain',BASE,-1,-1,0)
OPENING=((0,(0,1,2,0)),(255,(0,1,2,0)))


def cases(group):
    r=Random(194320+group)
    p=tuple(tuple(r.sample(range(8),8)) for _ in range(3))
    special,trigger=r.sample(range(3),2)
    pos=r.randrange(8)
    bit=r.randrange(2)
    return dict(keep=INSTALL,recode=(*INSTALL[:-1],1),plain=('plain',p,-1,-1,bit),
                memory=('memory',p,special,trigger,bit),load=('load',p,special,pos,bit))


def goals(group):
    r=Random(294320+group)
    return tuple((r.randrange(256),tuple(r.randrange(3) for _ in range(12))) for _ in range(128))


def operate(spec,u,xs):
    """Move a set of marked carriers by their destination locations."""
    mode,motions,special,control,bit=spec
    marked={k for k in range(8) if u>>k&1}
    latched=False
    answers=[]
    for x in xs:
        reverse=x==special and (latched if mode=='memory' else control in marked)
        p=motions[x]
        if reverse:
            marked={p[j] for j in marked}
        else:
            marked={p.index(j) for j in marked}
        if mode=='memory' and x==control:
            latched=not latched
        answers.append(int(0 in marked)^bit)
    return tuple(answers)


def port(spec,cap=32):
    """One call submits a complete run. Repeating a run incurs its full price."""
    log=[]
    def submit(u,xs):
        if not (type(u) is int and 0<=u<256 and type(xs) is tuple and len(xs)==4
                and all(type(x) is int and 0<=x<3 for x in xs)):
            raise ValueError('invalid trial')
        if len(log)>=cap:
            raise ValueError('trial allowance exhausted')
        ys=operate(spec,u,xs)
        log.append((u,xs,ys))
        return ys
    return submit,log
