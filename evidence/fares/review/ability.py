"""Finite fare-information audit. Inputs are the public model alone."""
from itertools import product
from math import comb, factorial, log2
import json
import resource
import time
import numpy as np

M = factorial(24) // (factorial(6)**4 * factorial(4))


def canon(words):
    d = {}
    return tuple(d.setdefault(z, len(d)) for z in words)


def classes(n, k=8):
    """Restricted growth strings for unlabeled groups."""
    if n == 0:
        yield ()
        return
    for w in classes(n-1,k):
        for i in range(min(max(w, default=-1)+2,k)):
            yield w+(i,)


def word(ids, delays):
    return [4*i+d-1 for i,d in zip(ids,delays,strict=True)]


def fare(w, classes, extend):
    last = [-10]*4
    t = n = 0
    for z in w:
        g = classes[z//4]
        t += 1 + z%4
        paid = last[g]+3 < t
        n += int(paid)
        if extend or paid:
            last[g] = t
    return n


def counting(m,n,M=M,radius=1):
    """Exact success upper bound as a fraction, allowing list size radius."""
    take = 0
    for k in range(n+1):
        cap = m**k * radius
        for e in range(k+1):
            seats = min(cap, M*comb(k,e)*(m-1)**e)
            take += comb(n,k) * (9-m)**(n-k) * seats * 72**(k-e)
            cap -= seats
    return take / (M * 80**n)


def windows():
    reps = {}
    for ds in product(range(1,5),repeat=7):
        ts = [0]
        for d in ds:
            ts.append(ts[-1]+d)
        intervals = tuple(sum(t-u<=3 for u in ts[:i]) for i,t in enumerate(ts))
        reps.setdefault(intervals,(1,)+ds)
    return list(reps),list(reps.values())


def fast_clean(colors, intervals, extend):
    """All fares from age horizons, without propagating wall clocks."""
    C = np.asarray(colors, dtype=np.int8)
    T = np.asarray(intervals,dtype=np.int8)
    fresh = [np.ones((len(C),len(T)),dtype=bool)]
    for j in range(1,8):
        hit = np.zeros_like(fresh[0])
        for lag in range(1,min(3,j)+1):
            visible = (C[:,j]==C[:,j-lag])[:,None] & (T[:,j]>=lag)
            hit |= visible if extend else visible & fresh[j-lag]
        fresh.append(~hit)
    return sum(a.astype(np.int8) for a in fresh)


def falling(n,k):
    return factorial(n)//factorial(n-k) if n>=k else 0


def multiplicity(c):
    """Number of full balanced partitions inducing one unlabeled pattern."""
    a = falling(4,max(c)+1)
    for i in set(c):
        a *= falling(6,c.count(i))
    v,rem = divmod(a*M,falling(24,len(c)))
    assert rem == 0
    return v


def channel_info(prob):
    p = 1/80 + (71/80)*prob
    return -(p*np.log2(p)).sum(-1) + .9*log2(.9) + .1*log2(1/80)


def first():
    """Enumerate all first actions modulo route labels and equivalent delays."""
    C = list(classes(8,4))
    lookup = {c:i for i,c in enumerate(C)}
    horizons,ds = windows()
    rows = list(classes(8))
    result = {}
    clean = [fast_clean(C,horizons,e) for e in (False,True)]
    seen = 0
    for n in range(1,9):
        routes = [w for w in rows if max(w)+1==n]
        cols = list(classes(n,4))
        weights = np.array([multiplicity(c) for c in cols],dtype=float)
        assert weights.sum()==M
        block = max(1,720//len(cols))
        for start in range(0,len(routes),block):
            q = routes[start:start+block]
            indices = [[lookup[canon(c[i] for i in r)] for c in cols] for r in q]
            nr = len(q)*len(ds)
            seen += nr
            off = np.arange(nr).reshape(len(q),1,len(ds))*9
            both = []
            for table in clean:
                values = table[indices]
                w = np.broadcast_to(weights[None,:,None],values.shape)
                hist = np.bincount((off+values).ravel(),weights=w.ravel(),
                                   minlength=nr*9).reshape(-1,9)
                assert np.all(hist.sum(1)==M)
                both.append(hist)
            for name,hist,mass in [('Issue',both[0],M),('Extend',both[1],M),
                                   ('Joint',sum(both),2*M)]:
                info = channel_info(hist/mass)
                ix = int(info.argmax())
                if name not in result or info[ix]>result[name]['bits']:
                    a,b = divmod(ix,len(ds))
                    result[name] = dict(bits=float(info[ix]),order=word(q[a],ds[b]),
                                       counts=hist[ix].astype(int).tolist())
    for val in result.values():
        val['classes'] = seen
    return result


def powers():
    out = {}
    for m in (2,4,5,7,8):
        p = np.array([int(i<m)/m for i in range(9)])
        out[m] = {'bits_per_order':float(channel_info(p)),
                  'exact_cap': [counting(m,n) for n in (14,30)]}
    return out


def regret():
    """Probability of an isolated pair in six disjoint slots, and risk bound."""
    count = 0
    for reset in product([False, True],repeat=5):
        # The edges between slots cost >=4 independently with probability 1/4.
        b = (True,)+reset+(True,)
        if any(a and c for a,c in zip(b,b[1:])):
            count += 3**(5-sum(reset))
    q = count/4**5
    floor = q*.75*(40/(24*24))*.5/4
    return {'isolated_pair_probability':q, 'wrong_partition_loss_floor':floor,
            'negative_head_tie_cap':(5*2)/80**2}


def revealed():
    w = word([0,1,2,3,0,1,2,4],[1]*8)
    out = {}
    for ext in (False,True):
        key = 'Extend' if ext else 'Issue'
        found = {}
        for p in classes(5,4):
            found.setdefault(fare(w,p,ext),p)
        assert sorted(found)==list(range(2-int(ext),9))
        out[key] = found
    return {'order':w,'classes':out}


def small_goals(rng):
    out = []
    for length,maximum in [(12,4),(16,3)]:
        for _ in range(128):
            ids = rng.integers(8,size=length).tolist()
            ds = rng.integers(1,maximum+1,size=length).tolist()
            if length==16:
                for t in range(1,16):
                    if rng.random()<.4:
                        ids[t] = ids[t-1]
            out.append(word(ids,ds))
    return out


def toys():
    """8-route prior with four groups of two, no anchors charged as information."""
    groups = [p for p in classes(8,4) if all(p.count(i)==2 for i in range(4))]
    bank = [(p,e) for e in (False,True) for p in groups]
    assert len(bank)==210
    rng = np.random.default_rng(5871)
    menu = []
    for _ in range(32):
        menu.append(rng.integers(32,size=8).tolist())
    for pat in ([0,4,8,1,4,8,13,17],[0,5,8,0,12,4,9,0]):
        for _ in range(32):
            relabel = rng.permutation(8).tolist()
            menu.append([4*relabel[z//4]+z%4 for z in pat])
    for _ in range(32):
        menu.append(word(rng.permutation(8).tolist(),[4,1]*4))
    menu.append([1]*8)
    goals = small_goals(rng)
    truth = np.array([[fare(w,p,e) for w in goals] for p,e in bank],dtype=np.int16)
    clean = np.array([[fare(w,p,e) for p,e in bank] for w in menu],dtype=int)
    # Paired errors and alternative offsets across buyer decisions.
    noise = (rng.random((210,30))<.10) * rng.integers(1,9,size=(210,30))
    offsets = 9*np.arange(len(menu))[:,None]+clean
    report = {}
    for source in ['Uniform','Entropy','EntropyClean']:
        traces = []
        for j in range(210):
            hits = np.zeros(210,dtype=int)
            posterior = np.full(210,1/210)
            selected = []
            for t in range(30):
                if source == 'Uniform':
                    a = t
                else:
                    prior = np.bincount(offsets.ravel(),np.broadcast_to(posterior,offsets.shape).ravel(),
                                        minlength=len(menu)*9).reshape(-1,9)
                    a = int(np.argmax(channel_info(prior)))
                y = (int(clean[a,j]) + (0 if source=='EntropyClean' else noise[j,t]))%9
                hits += clean[a]==y
                posterior = 72.**(hits-hits.max())
                posterior /= posterior.sum()
                if t in (13,29):
                    best = int(np.argmax(hits))
                    q = 1-np.minimum(4,np.abs(truth[best]-truth[j])).mean()/4
                    selected.append((int(j==best),int((hits==hits.max()).sum()),float(q)))
            traces.append(selected)
        rows = np.asarray(traces)
        report[source] = {}
        for name,chunk in [('Issue',rows[:105]),('Extend',rows[105:])]:
            report[source][name] = dict(correct=chunk[:,:,0].sum(0).astype(int).tolist(),
                                         ties=(chunk[:,:,1]>1).sum(0).astype(int).tolist(),
                                         mean_q=chunk[:,:,2].mean(0).tolist())
    return report


def main():
    t = time.process_time()
    out = dict(partitions=M,bits=log2(M),channels=powers(),witness=revealed(),
               best_first=first(),bounds=regret(),reduced=toys())
    out.update(cpu=round(time.process_time()-t,4),rss_kib=resource.getrusage(0).ru_maxrss)
    print(json.dumps(out,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
