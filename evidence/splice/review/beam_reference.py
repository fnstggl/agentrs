"""Standalone scalar search and direct reachable-table oracle for synthetic inputs."""
from collections import Counter
from itertools import product
import math
import numpy as np

NAMES = ("tested events invalid blocked pairs futures edges full pruned "
         "new proposals largest").split()


def tails(a):
    return [(x,) for x in range(a)]+list(product(range(a),repeat=2))


def compatible(a,rows):
    paid = {tuple(w):y for w,y in rows}
    known = [{q:paid[tuple(w)+q] for q in [()]+tails(a) if tuple(w)+q in paid}
             for w,y in rows]
    return np.array([[i!=j and all(left[t]==right[t] for t in left.keys() & right.keys())
                      for j,right in enumerate(known)] for i,left in enumerate(known)])


def advantage(a,rows,future,pair,mask,term):
    n = len(rows)
    p = np.zeros((n,n))
    b = np.zeros((n,a*(a+1)))
    eligible = [(i,j) for i in range(n) for j in range(i) if mask[i,j]]
    paid = {tuple(w) for w,y in rows}
    unseen = [(i,j) for i,(w,y) in enumerate(rows) for j,q in enumerate(tails(a))
              if tuple(w)+q not in paid]
    if term != "future":
        for i,j in eligible:
            p[i,j] = (1-2*float(pair[i,j]))/len(eligible)
    if term != "pair":
        for i,j in unseen:
            b[i,j] = (2*float(future[i,j])-1)/len(unseen)
    return p,b


def endpoint(a,op,word):
    x = 0
    for t in word:
        x = op[x*a+t]
    return x


def head(a,op,rows):
    label = {}
    for w,y in rows:
        state = endpoint(a,op,w)
        if label.setdefault(state,y) != y:
            return None
    majority = int(sum(y==0 for w,y in rows) < sum(y==1 for w,y in rows))
    return [label.get(i,majority) for i in range(len(op)//a)]


def orbit(a,op,order=None):
    """Canonical breadth-first name order, or None if there are unreachable names."""
    if order is None:
        order = list(range(a))
    states,table = [0],[]
    for u in states:
        for t in order:
            v = op[u*a+t]
            if v not in states:
                states.append(v)
            table.append(states.index(v))
    return tuple(table) if len(states)*a == len(op) else None


def exhaustive(a,rows,states):
    valid = set()
    for k in range(1,states+1):
        # Every reachable unary automaton is a simple chain from reset
        # followed by a return to one of its already encountered states.
        choices = ((tuple(range(1,k))+(v,) for v in range(k)) if a==1
                   else product(range(k),repeat=k*a))
        for op in choices:
            key = orbit(a,op)
            if key is not None and head(a,op,rows) is not None:
                valid.add(key)
    return valid


def complete_score(a,rows,table,coefficients):
    p,b = coefficients
    state = [endpoint(a,table,w) for w,y in rows]
    bits = head(a,table,rows)
    terms = [float(p[i,j]) for i,x in enumerate(state) for j in range(i) if state[j]==x]
    for i,(w,y) in enumerate(rows):
        for j,t in enumerate(tails(a)):
            bit = bits[endpoint(a,table,tuple(w)+t)]
            terms.append(float(b[i,j])*(2*bit-1))
    return math.fsum(terms)


def reference(a,rows,advantages,states=4,width=48,alternate=False,rounding=None):
    """Generate by individual missing-cell extensions. Preserve insertion order on ties."""
    p,b = (x.tolist() for x in advantages)
    work = Counter({k:0 for k in NAMES})
    fallback = int(sum(y for w,y in rows)>len(rows)/2)

    def evaluate(table):
        work["tested"] += 1
        label, destinations = {},[]
        stops,last = Counter(),Counter()
        for word,y in rows:
            u = 0
            for t,event in enumerate(word):
                key = u*a+event
                work["events"] += 1
                u = table[key]
                if u is None:
                    work["blocked"] += 1
                    stops[key] += 1
                    if t == len(word)-1:
                        last[key] += 1
                    break
            if u is not None and label.setdefault(u,y) != y:
                work["invalid"] += 1
                return None
            destinations.append(u)
        gaps = [k for k,x in enumerate(table) if x is None]
        pending = min(gaps,key=lambda k:(-last[k] if alternate else 0,-stops[k],k),
                      default=None)
        if pending is None:
            for s in range(len(table)//a):
                label.setdefault(s,fallback)
        total = 0.
        for i,u in enumerate(destinations):
            if u is None:
                continue
            for j,v in enumerate(destinations[:i]):
                if v == u:
                    total += p[i][j]
                    work["pairs"] += 1
            for symbol in range(a):
                v = table[u*a+symbol]
                work["edges"] += 1
                if v is None:
                    continue
                if v in label:
                    work["futures"] += 1
                    total += b[i][symbol]*(2*label[v]-1)
                for event in range(a):
                    w = table[v*a+event]
                    work["edges"] += 1
                    if w in label:
                        work["futures"] += 1
                        total += b[i][a+symbol*a+event]*(2*label[w]-1)
        return table,total,pending

    def rank(record):
        table,score,key = record
        return (-(score if rounding is None else round(score,rounding)),len(table))

    active = [evaluate((None,)*a)]
    finished = []
    while active:
        pending = []
        for table,score,key in active:
            used = len(table)//a
            for target in range(min(states,used+1)):
                work["proposals"] += 1
                candidate = table[:key]+(target,)+table[key+1:]
                if target == used:
                    candidate += (None,)*a
                    work["new"] += 1
                child = evaluate(candidate)
                if child is None:
                    continue
                if child[-1] is None:
                    work["full"] += 1
                    finished.append(child)
                else:
                    pending.append(child)
        work["largest"] = max(work["largest"],len(pending))
        work["pruned"] += max(0,len(pending)-width)
        active = sorted(pending,key=rank)[:width]
    result = sorted(finished,key=rank)
    return [list(r[0]) for r in result],np.array([r[1] for r in result]),dict(work)
