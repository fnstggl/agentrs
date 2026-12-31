"""Diagnose near-tied eight-bit information menus on fixed actual Joint prefixes."""
from collections import Counter
from decimal import Decimal, localcontext
from functools import lru_cache
import json
if __package__:
    from . import ask_read as a
else:
    import ask_read as a
np = a.np


def weights(state,j):
    # Leave the nominated connector unsummed. The product is integral.
    q = state.h.sum(-1)
    other = np.delete(q,j,axis=0).prod(0)
    return ((a.src.RELATIVE[:,None]*other)[:,:,None]*state.h[j]).ravel()


@lru_cache(None)
def hist(t):
    p = a.prior.menu()[0][t].reshape(144,8)
    bits = np.arange(256)[:,None]>>np.arange(8)&1
    products = np.where(bits,p[:,None],3200-p[:,None]).astype(object).prod(2)
    small = np.minimum(p,3200-p)
    return products,small


def signature(w,t):
    products,small = hist(t)
    out = sorted(w@products)
    given = Counter()
    for weight,row in zip(w,small):
        if weight:
            for num in row:
                given[int(num)] += weight
    return out,given


def score(sig):
    # For unequal signatures, recompute both entropy terms at higher precision.
    out,given = sig
    def logsum(count,total):
        p = Decimal(int(count))/int(total)
        return -p*p.ln()
    norm = sum(out)
    weight = sum(given.values())//8
    return (sum(logsum(n,norm) for n in out)-
            sum((logsum(i,3200)+logsum(3200-i,3200))*int(z) for i,z in given.items())/int(weight))


def audit():
    stats = Counter()
    changed = []
    exceptions = []
    for row in a.src.read('tapes-joint'):
        state = a.prior.Weights()
        for n,rec in enumerate(row['orders']):
            j = (n-2)%8 if n>=2 else 0
            msg = rec['message']
            pick = msg['offer']
            if n>=6:
                values = np.asarray(msg['detail']['values'])
                candidates = np.flatnonzero(values.max()-values<1.e-12)
                if len(candidates)>1:
                    stats['contexts'] += 1
                    w = weights(state,j)
                    proof = signature(w,pick)
                    independent = int(a.prior.lookup(state.check())[2][j].argmax())
                    address = [row['g'],row['k'],n+1,pick,independent]
                    if pick!=independent:
                        changed.append(address)
                    for i in candidates.tolist():
                        if i==pick:
                            continue
                        sig = signature(w,i)
                        stats['comparisons'] += 1
                        if proof==sig:
                            stats['proven_equals'] += 1
                            stats['independent_change_proved'] += int(i==independent)
                        else:
                            with localcontext() as ctx:
                                ctx.prec=60
                                difference = score(proof)-score(sig)
                            stats['negative'] += int(difference<0)
                            exceptions.append([*address,i,str(difference)])
            a.observe(state,n,j,pick,row['y'][n])
    return dict(count=stats,disagreements=changed,unequal_signatures=exceptions)


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
