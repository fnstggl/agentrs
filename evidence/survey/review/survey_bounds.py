"""Analytic checks and invented fixtures only. No public development or transfer draws."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import exp, cos, pi, acos
from random import Random
import json

N = 576
STEP = [(1,0),(0,1),(-1,0),(0,-1),(0,0)]
OPEN = [(0,(4,)*12),(300,(4,)*12)]
FLAT = ('Flat',None)


def move(u,d):
    x,y = STEP[d]
    return (u%24+x)%24 + 24*((u//24+y)%24)


def edges(word, law):
    u, path = word
    points = [u]
    ref = 0
    for k,d in enumerate(path):
        if k and d != path[k-1]:
            ref = k
        points.append(move(points[-1], d))
        index = {'Lag':max(0,k-1),'Run':ref,'Edge':k,'Start':0}[law]
        yield points[index], points[-1]


def measure(device,word,sign=1):
    law, feature = device
    if law in ('Flat','Key'):
        return tuple(sign*(1+(d == feature)) for d in word[1])
    return tuple(sign*(1+(feature[a]^feature[b])) for a,b in edges(word,law))


def canonical(law, bits):
    if min(bits)==max(bits):
        return FLAT
    return law,tuple(x ^ bits[0] for x in bits)


def cycle():
    # Alternate a horizontal step and a south step at every vertex pair.
    u = 0
    forward, backward, sites = [], [], set()
    for _ in range(48):
        d = []
        start = u
        for _ in range(6):
            for action in (2 if u//24==23 else 0,1):
                sites.add(u)
                d.append(action)
                u = move(u,action)
        forward.append((start,tuple(d)))
        backward.append((u,tuple(v^2 for v in reversed(d))))
    assert len(sites)==N and u==0
    return forward, backward


def constraints(rows,law):
    """BFS over signed edges. A None return certifies a contradiction."""
    graph = [[] for _ in range(N)]
    for w,answers in rows:
        assert len(w[1])==len(answers)
        for (a,b),z in zip(edges(w,law),answers):
            graph[a].append((b,z-1))
            graph[b].append((a,z-1))
    values = [None]*N
    roots = [None]*N
    for r in range(N):
        if values[r] is not None:
            continue
        values[r] = 0
        stack = [r]
        while stack:
            a = stack.pop()
            roots[a] = r
            for b,d in graph[a]:
                if values[b] is None:
                    values[b] = values[a]^d
                    stack.append(b)
                elif values[b] != (values[a]^d):
                    return None
    return tuple(values),tuple(roots)


def candidates(rows,all_modes=False):
    res = []
    for alternative in [FLAT]+[('Key',d) for d in range(4)]:
        if all(measure(alternative,w)==y for w,y in rows):
            res.append(alternative)
    for law in (('Run','Lag','Start','Edge') if all_modes else ('Run','Lag')):
        v = constraints(rows,law)
        if v:
            a,r = v
            assert len(set(r))==1
            spec = canonical(law,a)
            if spec != FLAT:
                res.append(spec)
    return res


def split(options):
    for u in range(N):
        for d,e in product(range(4),repeat=2):
            w = u,(d,e)
            if len({measure(z,w) for z in options}) == len(options):
                return u,(d,e)+(0,)*10
    raise AssertionError('no two-move split')


def price(n):
    return dict(orders=n,actions=n*15,resets=n,launches=n,moves=12*n,requests=n,replies=12*n)


def exercise(ask,adaptive):
    """Over-price all-site construction for fresh reset clones."""
    sign = ask(OPEN[0])[0]
    assert sign in (-1,1) and ask(OPEN[1]) == (sign,)*12
    rows = []
    def batch(words):
        for w in words:
            assert len(w[1])==12 and set(w[1]) <= set(range(4))
            rows.append((w,tuple(sign*v for v in ask(w))))
    f,b = cycle()
    batch(f)
    if adaptive:
        proposed = candidates(rows)
        batch([split(proposed)])
    else:
        batch(b)
    choices = candidates(rows)
    assert len(choices)==1
    return choices[0],sign


def separator(first, second):
    """A shortest distinguishing prefix, for canonical distinct behaviors."""
    for u,d in product(range(N), range(4)):
        if measure(first,(u,(d,))) != measure(second,(u,(d,))):
            return u,(d,)
    # First responses coincide, hence the fields differ at most by complementation.
    for u,d in product(range(N), range(4)):
        if measure(first,(u,(d,))) == (2,):
            for path in ((d,d^2),(d,d),(d,d,d)):
                if measure(first,(u,path)) != measure(second,(u,path)):
                    return u,path
    raise ValueError('equivalent')


def expanded(ask):
    """Fallback when Edge and Start are allowed as additional sources."""
    sign = ask(OPEN[0])[0]
    assert ask(OPEN[1]) == (sign,)*12
    rows = [(w,tuple(sign*z for z in ask(w))) for w in cycle()[0]]
    possible = candidates(rows,True)
    while len(possible)>1:
        u,p = separator(*possible[:2])
        w = u,p+(0,)*(12-len(p))
        y = tuple(sign*z for z in ask(w))
        possible = [s for s in possible if measure(s,w)==y]
    return possible[0],sign


def rank(rows):
    pivots = {}
    for row in rows:
        while row:
            k = row.bit_length()
            if k not in pivots:
                pivots[k] = row
                break
            row ^= pivots[k]
    return len(pivots)


def fixed_check():
    f,b = cycle()
    equations = []
    for w in f+b:
        for (s,t),(u,v) in zip(edges(w,'Run'),edges(w,'Lag')):
            equations.append((1<<s)^(1<<t)^(1<<(N+u))^(1<<(N+v)))
    assert rank(equations)==2*N-2
    tests = []
    for key in [FLAT]+[('Key',d) for d in range(4)]:
        rows = [(w,measure(key,w)) for w in f]
        opts = candidates(rows)
        launch,path = split(opts)
        tests.append(dict(target=key,branches=[k for k,_ in opts],launch=launch,moves=path[:2]))
        assert candidates(rows+[(w,measure(key,w)) for w in b]) == [key]
    return tests


def kernel(kind,keep):
    """Displacement distribution at a random scored step. keep includes accidental repeats."""
    out = Counter()
    for t in range(1,25):
        if kind=='Lag':
            out[1,0] += F(1) if t==1 else F(0)
            if t>1:
                p = (1-keep)/3
                out[0,0] += p
                out[1,1] += 2*p
                out[2,0] += keep
        else:
            for s in range(1,t+1):
                out[s%24,0] += keep**(s-1)*(1 if s==t else 1-keep)
    assert sum(out.values())==24
    return {k:v/24 for k,v in out.items()}


def mixture(kind):
    w = Counter()
    for t in (F(1,4),F(13,16)):
        for k,v in kernel(kind,t).items():
            w[k] += v/2
    return w


def uncovered(law,labels):
    """Exact probability that the two sites have different labels under fresh paths."""
    total = 0
    for (x,y),weight in mixture(law).items():
        pairs = 0
        for dx,dy in ((x,y),(-y,x),(-x,-y),(y,-x)):
            pairs += sum(labels[t] != labels[24*((t//24+dy)%24)+(t+dx)%24] for t in range(N))
        total += weight*int(pairs)/(4*N)
    return total


def prior():
    a = [exp(-k*k/4.5) if abs(k)<=6 else 0 for k in list(range(12))+list(range(-12,0))]
    cov = [sum(x*a[(i+d)%24] for i,x in enumerate(a)) for d in range(24)]
    rho = [z/cov[0] for z in cov]
    eig = [sum(x*cos(2*pi*j*i/24) for i,x in enumerate(a))/sum(a) for j in range(24)]
    result = dict(min_eigenvalue_1d=min(eig), laws={})
    for law in ('Lag','Run'):
        p = mixture(law)
        gain = sum(float(w)*acos(min(1,rho[x]*rho[y]))/pi for (x,y),w in p.items())
        result['laws'][law] = dict(gaussian_flat_accuracy=1-gain, gaussian_max_gain=gain,
                                   reset_probability=str(p[0,0]),iid_upper={})
        for n in (16,32):
            missed = N-13*(n-2)
            error = F(missed,2*N)*(1-p[0,0])
            result['laws'][law]['iid_upper'][n] = float(1-error)
    disagree = 0
    for keep in (F(1,4),F(13,16)):
        for t in range(2,25):
            for s in range(1,t+1):
                w = keep**(s-1)*(1 if s==t else 1-keep)
                disagree += float(w)*acos(min(1,rho[abs(s-2)]))/(pi*48)
    result.update(mode_disagreement=disagree, known_field_hidden_mode_upper=1-disagree/2)
    return result


def check():
    r = Random(900837)
    examples = [FLAT]+[('Key',d) for d in range(4)]
    for bits in [(1,)*N,(1,)+(0,)*(N-1),tuple(i%2 for i in range(N))]+[
            tuple(r.randrange(2) for _ in range(N)) for _ in range(3)]:
        examples.extend([(k,bits) for k in ('Lag','Run')])
    count = Counter()
    for z,sign,adaptive in product(examples,(-1,1),(False,True)):
        seen = []
        def ask(w):
            seen.append(w)
            return measure(z,w,sign)
        x,s = exercise(ask,adaptive)
        assert seen[:2] == OPEN and len(seen)==(51 if adaptive else 98)
        assert sign == s and x == (canonical(*z) if z[0] in ('Run','Lag') else z)
        count[len(seen)] += 1
    extended = Counter()
    extra = [(k,a) for k,a in examples if k not in ('Run','Lag')]
    extra += [(m,a) for k,a in examples if k=='Run' for m in ('Run','Edge','Start','Lag')]
    for z,s in product(extra,(-1,1)):
        used = []
        def offer(w):
            used.append(w)
            return measure(z,w,s)
        expected = canonical(*z) if z[0] not in ('Flat','Key') else z
        assert expanded(offer)==(expected,s) and len(used)<=54
        extended[len(used)] += 1
    return dict(extended=extended,fixed_rank=1150,key_branch_checks=fixed_check(),exercises=count,prior=prior(),
                prices={m:price(m) for m in (16,32,50,51,98)},
                missed={m:dict(outside_active_orders=N-13*(m-2),components=N-12*(m-2)) for m in (16,32)})


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True,separators=(',',':')))
