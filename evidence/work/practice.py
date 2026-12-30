"""Practice host, disjoint by Boolean law. Terminal utility only for cloned deployments."""
import random
import numpy as np

from lab.g2_live import GOAL, PRICE, grammar, start, plan, advance, describe, candidates
from lab.scoped import check, context, mask
from . import document


def practice(seed):
    """Set intersection, exception and odd parity over up to three attributes.
    No development truth table or complement may be drawn. Practice is shallow.
    """
    rng = random.Random(18236+seed)
    while True:
        a,b,c = rng.sample(range(6),3)
        shape = rng.randrange(8)
        def law(x):
            i,j,k = (x>>h & 1 for h in (a,b,c))
            return (i, i & j, i | j, i ^ j, (i ^ j) & k, (i | j) ^ k,
                    (i & j) ^ k, (i & (1-j)) | k)[shape]
        truth = np.array([law(x) for x in range(64)],dtype=np.uint8)
        signature = int.from_bytes(np.packbits(truth, bitorder='little').tobytes(),'little')
        if signature not in EXCLUDED and any(truth[::9]) and ((signature % 13 < 2) == (seed >= 1000000)):
            return truth


EXCLUDED = {mask(t) for t in document.references()}


def example(seed, agent=None):
    """One paired training prefix. Clone each possible purchase. Continue with
    the same fixed version-space strategy conditional on its reply. The learner
    receives measured utility differences, never the world's syntax.
    """
    g = grammar()
    truth = practice(seed)
    rng = random.Random(202612+seed)
    focus = rng.choice([0,1,2,3,4,5,None,None,None])
    weights = np.asarray(GOAL if focus is None else [1+(x>>focus&1)*4 for x in range(64)])
    weights = weights / weights.sum()
    price = .12 if rng.random()<.15 else PRICE
    initial = [(w,int(truth[context(w)])) for w,_ in document.examples(0,seed%2)]
    s = start(initial,tuple(weights),price)
    n = rng.randrange(8)
    for _ in range(n):
        if agent is None:
            event = plan(s,rng.choice(['information','coverage','random']),None)
        else:
            event = plan(s,'live',agent)
        x = event['x']
        advance(s,x,int(truth[x]),event['slots'])
    ids,valid,seq,f,stats = describe(s)
    pool = s.active
    # All survivors fit both polarities perfectly. Thus the independent
    # majority refit is the identity on every branch here.
    def quality(index):
        return (g.pred[index]==truth) @ weights
    base = quality(pool[0])
    delta = np.zeros((64,2),dtype='f')
    work = pairs = 0
    for x in np.flatnonzero(valid):
        second = pool[g.pred[pool,x]==truth[x]]
        check(len(second)>0)
        value = quality(second[0])
        delta[x,0] = value-base-price
        # A second paid decision can resolve a downstream ambiguity.
        # Stop at the cap or if there is only one consistent program.
        if n==7 or len(second)==1:
            delta[x,1] = delta[x,0]
        else:
            p = g.pred[second].mean(0)
            z = int(np.minimum(p,1-p).argmax())
            check(valid[z] and x != z)
            final = second[g.pred[second,z]==truth[z]]
            delta[x,1] = quality(final[0])-base-2*price
            work += 64*len(second)+len(second)
            pairs += 1
        work += len(pool)
    # Matched continuation, shared sample, only availability of the
    # distinction changes. Compare retaining one candidate as first choice
    # to deleting it, then force identical recovery from scratch on rejection.
    query = int(np.where(valid,f[:,7],-1).argmax())
    viable = [i for i in ids if g.pred[i,query]==truth[query]]
    fallback = pool[g.pred[pool,query]==truth[query]][0]
    def deploy(order):
        return quality(next(iter(order),fallback))
    gains = [deploy([i]+viable if i in viable else viable) -
             deploy([j for j in viable if j!=i]) for i in ids]
    joint = deploy(viable)-deploy(viable[2:])
    return seq,f,stats,valid,delta,gains,dict(choices=int(valid.sum()),second=pairs,
             inspections=work,prefix=n,base=float(base),joint=float(joint),retentions=len(ids),
             signature=int.from_bytes(np.packbits(truth,bitorder='little').tobytes(),'little'))
