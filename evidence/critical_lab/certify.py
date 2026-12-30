"""Reconstruct every compatible activity comparability graph for small envelopes.
No dependency labels. Return a concrete linear extension witnessing each graph."""
from paths import *
from functools import lru_cache
import json

def orientation(g):
    # Choose the next activity in a linear extension. If an earlier
    # neighbour u precedes v, every remaining neighbour of v must also
    # be a neighbour of u. This condition for all triples is sufficient.
    neigh=[0]*N
    for i,(a,b) in enumerate(combinations(range(N),2)):
        if g&(1<<i):
            neigh[a]|=1<<b
            neigh[b]|=1<<a
    @lru_cache(None)
    def order(left):
        if not left:return ()
        choices=left
        while choices:
            k=choices&-choices
            choices-=k
            near=neigh[k.bit_length()-1]
            rest=left-k
            if any(neigh[j]&k and rest&near&~neigh[j] for j in range(N) if not left&(1<<j)):continue
            tail=order(rest)
            if tail is not None:return (k.bit_length()-1,)+tail
        return None
    return order(B-1)

def candidates(b):
    # g must contain no forbidden mask, and each observed completion
    # needs a clique attaining equality. Constrain the unknown bits
    # simultaneously by vector filtering.
    free=list(map(int,BIT[b.free]))
    if len(free)>21:raise OverflowError("exact limit")
    possible=np.array([b.lo],dtype=np.int64)
    for bit in free:possible=np.r_[possible,possible|bit]
    seen=set()
    for f in map(int,b.forbidden):
        if f&~b.hi or f&~b.lo in seen:continue
        seen.add(f&~b.lo)
        possible=possible[(possible&f)!=f]
    for group in b.req:
        clauses=sorted(set(int(k)&~b.lo for k in CODE[group]))
        if 0 in clauses:continue
        good=np.zeros(len(possible),bool)
        for f in clauses:good|=(possible&f)==f
        possible=possible[good]
    return possible

def certify(tape):
    b=Belief(tape)
    pool=candidates(b)
    oriented=[int(x) for x in pool if orientation(int(x)) is not None]
    return list(map(int,pool)),oriented

def ordercheck(g,order):
    reach=[1<<j for j in range(N)]
    for i,v in enumerate(order):
        for u in order[:i]:
            if int(CODE[(1<<u)+(1<<v)])&g:reach[v]|=reach[u]
    return sum(1<<i for i,(u,v) in enumerate(combinations(range(N),2)) if reach[v]&(1<<u) or reach[u]&(1<<v))

def main():
    for r in map(json.loads,open('results.jsonl')):
        if r['kind'] not in ('fork','relay'):continue
        paid=r['first']+[[x,y] for x,y,_ in r['control']['learn']['actions']]
        for ns,tape in ((16,paid),(32,paid+r['extra'])):
            pools,h=certify(tape)
            g=r['posthoc']['pair_graph']
            assert g in h
            live=r['posthoc']['bank'][0]
            assert ns==32 or live in pools
            assert all(ordercheck(z,orientation(z))==z for z in h[:50])
            diff=next((u^h[0] for u in h if u!=h[0]),0)
            bit=diff&-diff
            witness=None
            if bit:
                other=next(u for u in h if (u^h[0])&bit)
                graphs=[h[0],other]
                x=M[PAIR[bit.bit_length()-1]].tolist()
                witness=dict(graphs=graphs,order=[orientation(t) for t in graphs],x=x,y=[int(value(paths(t),x)[0]) for t in graphs])
                assert witness['y'][0]!=witness['y'][1]
            print(json.dumps(dict(i=r['seed'],kind=r['kind'],n=ns,feasible=len(pools),legal=len(h),live_legal=live in h,
                bank_legal=len(set(h)&set(r['posthoc']['bank'])),witness=witness)),flush=True)
if __name__=='__main__':main()
