"""Conventional adaptive inverse. Every decision is reconstructed from public prefixes."""
from random import Random
from .port import model,check

CODES = list(range(1,14))+list(range(18,31))
BITS = [[0]+[3+2*((c>>j)&1) for c in CODES] for j in range(5)]
DIAGNOSTIC = [[2]+[3]*26,[4]+[3]*26,*BITS[:2]]


def pad(n):
    r = Random(413803)
    for _ in range(n+1):
        u = [[r.randrange(8) for _ in range(27)] for _ in range(4)]
    return u


def pulse(a,b,size):
    v = [3]*27
    v[a] -= size
    v[b] += size
    return v


def batch(anchor,wires,step,carry):
    targets = [pulse(anchor,w,step) for w in wires]
    targets += [[3]*27 for _ in range(4-len(targets))]
    if not carry:
        return targets
    return [[3+x-y for x,y in zip(v,u)] for v,u in zip(targets,[[3]*27]+targets)]


def infer(x,y):
    """Return proposed current model, next purchase or None and the inference trace."""
    n = len(x)
    if n==2:
        return model('flat'), DIAGNOSTIC, dict(decision='detect')
    check(x[2]==DIAGNOSTIC and y[0][0] in (0,7))
    z = [[7-v if y[0][0] else v for v in row] for row in y]
    if z[2][0]==3:
        check(z[2][1]==3)
        if n==3:
            return model('tap',tap=1), [*BITS[2:],[3]*27], dict(decision='tap')
        check(x[3][:3]==BITS[2:])
        code = sum((v-3)<<j for j,v in enumerate(z[2][2:]+z[3][:3]))
        return model('tap',tap=CODES.index(code)+1),None,dict(decision='identified',used=4)
    check(z[2][0]==2 and z[2][1] in (3,4))
    carry = z[2][1]==4
    take = 3
    unresolved = []
    pending = []
    def split(items,width,step):
        nonlocal take
        blocks = []
        for _ in range(2):
            ref,*others = items
            known = [ref]
            for pos in range(0,len(others),4):
                sub = others[pos:pos+4]
                word = batch(ref,sub,step,carry)
                if take>=n:
                    pending.append(word)
                    break
                check(x[take]==word)
                running = 0
                for t,v in enumerate(sub):
                    running = z[take][t]-3+(running if carry else 0)
                    check(running in (0,-1))
                    if running==0:
                        known.append(v)
                take += 1
                if len(known)>width:
                    return []
            if pos+len(sub)<len(others) or pending:
                unseen = others[pos:]
                unresolved.append([ref,width-len(known),len(unseen)])
                known.extend(unseen[:width-len(known)])
            check(len(known)==width)
            blocks.append(known)
            items = [j for j in items if j not in known]
        return [*blocks,items]

    parents = split(list(range(27)),9,3)
    if not parents:
        check(not carry)
        return model('flat'),None,dict(decision='flat',used=take)
    groups = [group for branch in parents for group in split(branch,3,1)]
    order = [j for group in groups for j in group]
    graph = model('carry' if carry else 'drop',order)
    return graph, pending[0] if pending else None, dict(decision='tree',used=take,missing=unresolved)


def choose(x,y):
    _,word,details = infer(x,y)
    return (pad(len(x)) if word is None else word),details


def solve(x,y):
    spec,_,info = infer(x,y)
    return spec,info
