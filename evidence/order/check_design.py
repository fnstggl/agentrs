"""Independent hypothesis audit. Verify every paid prefix and expose ties."""
import json, itertools, glob
from collections import Counter


def accepts(p,x):
    stream=iter(x)
    return int(all(a in stream for a in p))


def check(s):
    # Reconstruct memory solely from history observations.
    paths=[''.join(p) for n in (2,3,4) for p in itertools.permutations("0123456789",n)]
    edges=[]
    for job in s['mem']['examples']:
        edges.extend(p for p in paths[:90] if len({accepts(p,x)^y for x,y in job['rows']})==1)
    assert sorted(edges)==sorted(s['mem']['edges'])
    def defect(p):
        return sum(p[i:i+2] not in edges for i in range(len(p)-1))
    missing={p:defect(p) for p in paths}
    count=Counter((len(p),missing[p]) for p in paths)
    bylen=Counter(map(len,paths))
    weight={p:.10/bylen[len(p)]+[.65,.25,0,0][missing[p]]/count[len(p),missing[p]] for p in paths}
    out=[]
    for t in s['tasks']:
        # True target used only to check replies and final outcomes.
        target,sign=t['pattern'],t['sign']
        live=t['arms']['live']
        opening=t['open']
        for x,y in opening+t['tail']:
            assert accepts(target,x)^sign==y
        pool={p:accepts(p,opening[0][0])^opening[0][1] for p in paths}
        for x,y in opening:
            pool={p:b for p,b in pool.items() if accepts(p,x)^b==y}
        def best():
            return min(pool,key=lambda p:(-weight[p],p))
        assert best()==live['initial']
        for x,prob,lead,size,index,y in live['trace']:
            assert len(pool)==size and lead==best() and len(x)==20
            pred=sum(weight[p] for p,b in pool.items() if accepts(p,x)^b)/sum(weight[p] for p in pool)
            assert abs(prob-pred)<1e-10
            assert accepts(target,x)^sign==y
            pool={p:b for p,b in pool.items() if accepts(p,x)^b==y}
        p=best()
        assert p==live['p'] and len(pool)==live['left']
        ties=sorted(u for u in pool if weight[u]==weight[p])
        assert len(ties)==live['ties']
        if not t['scores']['16']['live']['exact']:
            assert target in ties and p!=target
            # A counterfactual only. Never give this observation to the learner.
            witness=p.ljust(20,p[-1])
            assert (accepts(p,witness)^pool[p])!=(accepts(target,witness)^sign)
            later=next(i for i,(x,y) in enumerate(t['tail'],17) if accepts(p,x)^pool[p]!=y)
            out.append(dict(h=t['h'],twin=t['twin'],target=target,ties=ties,survivors=len(pool),
                            chosen=p,first_refutation=later,separating_word=witness))
    return out


if __name__=='__main__':
    files=sorted(glob.glob('872??.json'))
    assert len(files)==16
    print(json.dumps([row for f in files for row in check(json.load(open(f)))]))
