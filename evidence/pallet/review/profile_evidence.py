"""Independent synthetic fixtures and algebraic checks for profile_limit."""
import json
import random
import resource
from fractions import Fraction
from itertools import product
from time import process_time
if __package__:
    from .profile_limit import GAUGE, buyer, solve
else:
    from profile_limit import GAUGE, buyer, solve


def trace(profiles, x, shift=0):
    H,A,y = [0]*7,[0]*7,[]
    for a in x:
        v,r = divmod(a,2)
        i,l = divmod(v,5)
        row = profiles[i]
        cells = tuple(range(l,l+3))[::(-1 if r else 1)]
        k = row[6]
        z = max(H[j] - b + (0 < A[j] != k > 0) for j,b in zip(cells,row[:3]))
        T = row[3:6]
        for j,t in zip(cells,T):
            A[j] = row[7]
            H[j] = t + z
        y.append(max(T) + z + shift)
    return y


def signature(P):
    m = [max(t[3:6]) for t in P]
    weights = {}
    for i,j,r,s,h in product(range(12),range(12),range(2),range(2),range(3)):
        a,b = P[i],P[j]
        d = a[3:6][::(-1 if r else 1)]
        u = b[:3][::(-1 if s else 1)]
        w = max(t-z for t,z in zip(d[h:],u)) + (0 < a[7] != b[6] > 0)
        weights[10*i+r,10*j+s+2*h] = m[j]+w-m[i]
    return m, weights


def equivalent(P,Q):
    return signature(P) == signature(Q)


def history(P, word):
    m,w = signature(P)
    z = []
    for t,c in enumerate(word):
        y = m[c//10]
        for s,p in enumerate(word[:t]):
            h = c%10//2-p%10//2
            if abs(h) > 2:
                continue
            r1 = p%2 ^ (h<0)
            r2 = c%2 ^ (h<0)
            y = max(y, z[s]+w[10*(p//10)+r1,10*(c//10)+r2+2*abs(h)])
        z.append(y)
    return z


def arguments():
    body = [GAUGE.copy() for _ in range(12)]
    std = signature(body)
    mismatch = {}
    for i in range(1,12):
        for j in range(1,12):
            changed = [r.copy() for r in body]
            changed[i][4] -= 1
            changed[j][1] += 1
            m, w = signature(changed)
            flips = [a for a in w if w[a] != std[1][a]]
            assert m == std[0] and len(flips) == 4
            assert all(p//10==i and q//10==j and q%10//2==1 for p,q in flips)
            mismatch[i,j] = len(flips)
    for i in range(1,12):
        for e in (0,2):
            changed = [r.copy() for r in body]
            changed[i][3+e] -= 1
            m,w = signature(changed)
            flips = [a for a in w if w[a] != std[1][a]]
            assert len(flips)==24
            assert all(p//10==i and (p%2)==(e==0) and q%10//2==2 for p,q in flips)
    invisible = [GAUGE]+[[0,0,0,4,3,4,0,0] for _ in range(11)]
    assert equivalent(body,invisible)
    return dict(pair_variants=len(mismatch),single_edge_variants=22,required_contacts=143,
                minimum_orders=2+(143+4)//5)


def key_limit():
    # Five top and five bottom incidences fully connected after order 16.
    # Enumerate all 12 unconstrained incidence bits to check every fair pair.
    counts = [[0]*11 for _ in range(11)]
    signatures = set()
    for bits in product(range(2),repeat=12):
        sigma = []
        for i in range(11):
            for j in range(11):
                d = (0 if i<5 else bits[i-5]) ^ (0 if j<5 else bits[j+1])
                counts[i][j] += d
                sigma.append(d)
        signatures.add(bytes(sigma))
    assert len(signatures)==4096
    assert sum(c==2048 for a in counts for c in a)==96
    r = Fraction(11,12)
    def misses(length):
        second = Fraction(96,144)*Fraction(19,25)/2
        later = sum((Fraction(6*10,144)*r**(t-3)+Fraction(6*5,144)*r**(t-2))/10
                    for t in range(3,length+1))
        return second+later
    return dict(functions=len(signatures), free_pairs=96,
                ceiling_keyed_q=float(1-(misses(12)+misses(16))/28),
                lengths={n:float(1-misses(n)/n) for n in (12,16)})


def synthetic(rng):
    options = [b for b in product(range(3),repeat=3) if min(b)==0]
    return [GAUGE]+[list(rng.choice(options))+[rng.randint(3,5) for _ in range(3)]+
                    [rng.randint(1,2),rng.randint(1,2)] for _ in range(11)]


def exercise(P, zero):
    t = process_time()
    data = buyer(lambda row: trace(P,row,zero))
    buy_time = process_time()-t
    x,y = data['x'],data['y']
    assert len(x) == len(y) == 32 and all(len(q)==6 for q in x+y)
    assert all(type(a)==int and 0<=a<120 for q in x for a in q)
    assert all(len(e['forecast']) == 6 and e['ordinal']==i+1 for i,e in enumerate(data['events']))
    out = {}
    for n in (16,20,32):
        t = process_time()
        (kind,rows),stats = solve(x[:n], y[:n])
        elapsed = process_time()-t
        Q = [GAUGE]+rows
        assert all(trace(Q,word,zero)==h for word,h in zip(x[:n],y[:n]))
        if n == 16:
            counts = [sum(p+c==q for word,answers in zip(x,y) for p,q in zip(trace(Q,word),answers))
                      for c in range(-2,3)]
            assert counts[zero+2] >= 112
        equal = equivalent(P,Q)
        assert not stats['resolved'] or equal
        out[n] = dict(solve_cpu=elapsed,cert=stats['resolved'],equal=equal,unknown=stats['unknown'])
    return out,buy_time


def run(groups=64):
    t = process_time()
    lower = arguments()
    limit = key_limit()
    rng = random.Random('contrast-profile-v1')
    rows = []
    clocks = []
    for _ in range(groups):
        P = synthetic(rng)
        x = [rng.randrange(120) for _ in range(48)]
        assert history(P,x)==trace(P,x)
        s = rng.randrange(-2,3)
        for C in (P,[p[:6]+[0,0] for p in P]):
            d,b = exercise(C,s)
            rows.append(d)
            clocks.append(b)
    return dict(bounds=lower, bridge16=limit, groups=groups, paired=['Keyed','Relief'], histories=len(rows),
                caps={n:dict(exact=sum(r[n]['equal'] for r in rows),
                             certified=sum(r[n]['cert'] for r in rows),
                             peak_solve_cpu=max(r[n]['solve_cpu'] for r in rows),
                             inexact_profile=sum(r[n]['unknown'] > 0 for r in rows)) for n in rows[0]},
                charges_per_tape=dict(orders=32, resets=32, commands=192, reads=32,
                                      input_fields=576, output_readings=192),
                max_buyer_cpu=max(clocks),cpu_seconds=process_time()-t,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
