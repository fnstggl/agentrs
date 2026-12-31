"""Constructive contact tomography and a sufficient behavioral certificate.

Public interface only. Diagnostic solver supports *its own* order schedule.
All variable indices are zero-based. No search over device IDs.
"""
from collections import defaultdict
from itertools import product

OPEN = [[4] * 6, [0, 8] * 3]
GAUGE = [0, 0, 0, 4, 4, 4, 0, 0]
EDGES = [[10*i + 8, 4, 10*i, 4, 10*i + 8, 6] for i in range(1, 12)]
PAIRS = [(1,1), (1,9), (9,1), (1,10), (10,1), (1,11), (11,1)]
KEYS = [[10, 10*j+4, 18, 8, 10*p+4, 10*q] for j, (p, q) in enumerate(PAIRS, 2)]
PLAN = OPEN + EDGES + KEYS


def pulse(symbol, start):
    return 10*(symbol//2) + 2*start + symbol % 2


def decode(a):
    return 2*(a//10) + (a%2), a%10//2


def canonical(x, y):
    """Recover M, edge geometry and (partial at 16) key incidences."""
    assert 13 <= len(x) == len(y) <= 32 and x[:20] == PLAN[:len(x)]
    shift = y[0][0]-4
    assert -2 <= shift <= 2
    assert y[0] == [4*i+shift for i in range(1, 7)]
    assert y[1] == [4*i+shift for i in (1,1,2,2,3,3)]
    M, A, B = [4], [0, 0], [0, 0]
    D = [(0,) if i % 12 == 0 else None for i in range(24)]
    for i, (a,b,c,d,e,f) in enumerate(y[2:13], 1):
        m = a-shift
        M.append(m)
        l, r = 4+a-b, 4+c-d
        p, q = m+d-e, m+b-c
        assert 3 <= m <= 5 and 0 <= min(l,r,p,q) and max(l,r) <= m-3 and max(p,q) <= 2
        A.extend([l,r])
        B.extend([p,q])
        D[i] = tuple(t for t in range(m-2) if min(l,r,t) == 0 and min(l,t) == 4+e-f)
        D[12+i] = tuple(t for t in range(3) if min(p,q,t) == 0)
        assert D[i] and D[12+i]
    table = {}
    for j, ((a,b,c,d,e,f), (p,q)) in enumerate(zip(y[13:20], PAIRS), 2):
        assert d-c == 4
        table[1,j] = b-a-M[j]+A[3]+B[2*j]
        table[j,1] = c-b-M[1]+A[2*j+1]+B[2]
        table[p,q] = f-e-M[q]+A[2*p]+B[2*q+1]
        assert e-d == M[p]-B[2*p+1]
    assert set(table.values()) <= {0,1}
    off = table.get((1,1), 0)
    # Each observed incidence is a complete star edge. Fill unknowns with zero.
    delta = [[int(i>0 and j>0) * (table.get((i,1), 0)^off^table.get((1,j), 0))
              for j in range(12)] for i in range(12)]
    return shift, M, A, B, delta, D


def value(A, B, u, v, s, a, b):
    """Deficit to subtract for a previous symbol u and new v shifted s=0 or 1."""
    if s:
        return min(A[u^1]+b, a+B[v])
    return min(A[u]+B[v], A[u^1]+B[v^1], a+b)


def narrow(dom, facts):
    changed = True
    while changed:
        changed = False
        for a, b, R in facts:
            for j, k, p in ((a,b,0), (b,a,1)):
                keep = tuple(t for t in dom[j] if any(u[p] == t and u[1-p] in dom[k] for u in R))
                if not keep:
                    return False
                changed |= keep != dom[j]
                dom[j] = keep
    return True


def update(row, answers, M, A, B, delta, D, facts):
    (u, pos), old = decode(row[0]), answers[0]
    for cmd, h in zip(row[1:], answers[1:]):
        v, hpos = decode(cmd)
        s = hpos-pos
        assert 0 <= s <= 1
        i, j = u//2, v//2
        z = M[j]+delta[i][j]-(h-old)
        R = tuple((a,b) for a in D[i] for b in D[12+j] if value(A,B,u,v,s,a,b) == z)
        if len(R) < len(D[i])*len(D[12+j]):
            facts.append((i,12+j,R))
        u, pos, old = v, hpos, h
    assert narrow(D, facts)


def table(A, B, D, facts):
    """Distinct local possibilities under projected domains, ignoring correlations."""
    out = {}
    allowed = defaultdict(list)
    for a,b,R in facts:
        allowed[a,b].append(R)
    for u, v, s in product(range(24), range(24), range(2)):
        i, j = u//2, v//2+12
        if len(D[i]) == len(D[j]) == 1:
            continue
        cells = defaultdict(list)
        for a, b in product(D[i], D[j]):
            if any((a,b) not in R for R in allowed[i,j]):
                continue
            cells[value(A,B,u,v,s,a,b)].append((a,b))
        if len(cells) > 1:
            n = sum(map(len,cells.values()))
            # Deterministic integer scores, flooring each component.
            drop = sum(len(c)*(len(D[i])+len(D[j])-len({a for a,b in c})-len({b for a,b in c}))
                       for c in cells.values())
            sep = n*n-sum(len(c)**2 for c in cells.values())
            out[u,v,s] = (36*drop*100)//n + (36**2*sep)//(n*n)
    return out


def choose(A, B, D, facts):
    """Two triplets joined with shift zero. Avoid reusing unresolved margins."""
    W = table(A,B,D,facts)
    if not W:
        return [4]*6, dict(free=0)
    excluded = set()
    row = []
    offers = []
    pos = 0
    for _ in range(2):
        incoming = [(0,0,0)]*24
        outgoing = [(0,0,0)]*24
        for (u,v,s), gain in W.items():
            if u//2 in excluded or 12+v//2 in excluded:
                continue
            incoming[v] = max(incoming[v], (gain,-u,-s))
            outgoing[u] = max(outgoing[u], (gain,-v,-s))
        _, vv = max((incoming[v][0]+outgoing[v][0],-v) for v in range(24))
        v = -vv
        g1, uu, ds = incoming[v]
        g2, ww, dt = outgoing[v]
        u,w = -uu,-ww
        row.extend((pulse(u,pos),pulse(v,pos-ds),pulse(w,pos-ds-dt)))
        for i in (u//2,v//2,12+v//2,12+w//2):
            if len(D[i]) > 1:
                excluded.add(i)
        offers.append([g1,g2])
        pos -= ds+dt
    return row, dict(free=len(W),utility=offers)


def extend(D, facts):
    D = D.copy()
    if not narrow(D, facts):
        return
    for j, values in enumerate(D):
        if len(values) > 1:
            for v in values:
                D[j] = (v,)
                out = extend(D, facts)
                if out is not None:
                    return out
            return
    return [x[0] for x in D]


def solve(x, y):
    """Protocol extension. Decline other schedules for a separately charged fallback."""
    if len(x) < 13 or x[:20] != PLAN[:len(x)] or any(
            b%10//2 - a%10//2 not in (0,1)
            for r in x[20:] for a,b in zip(r,r[1:])):
        return None, dict(supported=False)
    shift,M,A,B,delta,D = canonical(x,y)
    facts = []
    for row, answers in zip(x[20:], y[20:]):
        assert answers[0] == shift+M[row[0]//10]
        update(row,answers,M,A,B,delta,D,facts)
    cert = len(x)>=20 and not table(A,B,D,facts)
    actual = extend(D,facts)
    assert actual is not None
    mode = 3 if any(map(any,delta)) else 2
    rows = []
    for i,m in enumerate(M[1:],1):
        bb = [B[2*i], actual[12+i], B[2*i+1]]
        tt = [m-A[2*i],m-actual[i],m-A[2*i+1]]
        kk = [1+(delta[1][i]^delta[1][1]),1+delta[i][1]] if mode == 3 else [0,0]
        rows.append(bb+tt+kk)
    return [mode,rows], dict(supported=True, resolved=cert, unknown=sum(len(d)>1 for d in D),
                            shift=shift, constraints=len(facts))


def forecast(x,y,cmd):
    """Default gauge until profiles measurable, then a compatible completion."""
    c = y[0][0]-4 if y else 0
    if len(x)<13:
        rows = [GAUGE]*12
    else:
        (_,spec),_ = solve(x,y)
        rows = [GAUGE]+spec
    result = []
    sites = [(0,0)]*7
    for w in cmd:
        row = rows[w//10]
        l, rev = divmod(w%10,2)
        loc = [l+2,l+1,l] if rev else [l,l+1,l+2]
        z = max(sites[j][0]-row[k]+(0 < sites[j][1] != row[6] > 0)
                for k,j in enumerate(loc))
        for k,j in enumerate(loc):
            sites[j] = (z+row[3+k],row[7])
        result.append(max(row[3:6])+z+c)
    return result


def buyer(ask):
    """All choices and diagnostic forecasts precede their respective calls."""
    x,y,events = [], [], []

    def commit(cmd,event):
        event.update(ordinal=len(x)+1,forecast=forecast(x,y,cmd))
        events.append(event)
        x.append(cmd.copy())
        y.append(ask(cmd.copy()))

    for i,cmd in enumerate(PLAN):
        commit(cmd,dict(stage='anchor' if i<2 else 'geometry' if i<13 else 'key'))
    _,M,A,B,delta,D = canonical(x,y)
    facts = []
    for _ in range(12):
        cmd,event = choose(A,B,D,facts)
        event['stage'] = 'center'
        commit(cmd,event)
        update(cmd,y[-1],M,A,B,delta,D,facts)
    return dict(x=x,y=y,events=events)
