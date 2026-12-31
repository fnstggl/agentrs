"""Generate paired writes, quotient by behavior and send actual D01 nodes."""
from collections import deque
from functools import lru_cache
from itertools import combinations
from bookflow.compile import Emitter
from lab.graph import check
from work.route import require


def step(rule,state,t):
    j,b = divmod(t,2)
    a,v = state
    h = 0 if a==-1 else 1 if a==j else 2
    return (j if rule>>h&1 else a,b if rule>>(3+h)&1 else v)


def separate(first,second):
    init = ((-1,0),(-1,0))
    q = deque([(init,[])])
    seen = {init}
    while q:
        (a,b),w = q.popleft()
        for t in range(6):
            u,v = step(first,a,t),step(second,b,t)
            if u[1]!=v[1]:
                return w+[t]
            if (u,v) not in seen:
                seen.add((u,v))
                q.append(((u,v),w+[t]))
    return None


def generate(draw):
    reps = {}
    for i in sorted(set(draw),key=lambda t:(t.bit_count(),t)):
        require(type(i) is int and 0<=i<64,'rule')
        j = next((r for r in reps if separate(i,r) is None),i)
        reps.setdefault(j,[]).append(i)
    return reps


@lru_cache(1)
def rules():
    return tuple(generate(range(64)))


def catalog():
    reps = generate(range(64))
    return dict(classes=list(reps.items()),witnesses=[[a,b,separate(a,b)]
                for a,b in combinations(reps,2)])


def compile_terms(terms):
    check(len(terms)==6)
    e = Emitter()
    t = e.node('input')
    key = e.gather(t,[j//2 for j in range(21)])
    value = e.gather(t,[j%2 for j in range(21)])
    out = e.literal(0)
    for r,m in terms:
        check(type(r) is int and 0<=r<64 and type(m) is int and 0<=m<1024)
        a,b = e.cell(-1),e.cell()
        addr,old = e.read(a),e.read(b)
        permit = e.eq(e.gather(key,[m>>j&1 for j in range(11)]),e.literal(1))
        p,q = e.eq(addr,e.literal(-1)),e.eq(addr,key)
        for j,(cell,x,v) in enumerate(((a,key,addr),(b,value,old))):
            vals = [x if r>>(j*3+i)&1 else v for i in range(3)]
            item = e.choose(p,vals[0],e.choose(q,vals[1],vals[2]))
            e.write(cell,e.choose(permit,item,v))
        out = e.add(out,old)
    prog = e.finish(out)
    check(len(prog.ops)<=240 and len(prog.initial)<=24)
    return prog
