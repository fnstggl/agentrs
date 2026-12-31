"""Deployment witnesses, no scored cases and no learner feedback."""
from time import process_time
from itertools import permutations
from lab.joints import build
from .infer import CATALOG,compile_bits,design
from .design import pair,conflict
from .records import commit_once,require,digest
from .interface import costs


def record():
    start = process_time()
    r = []
    # A link alone can always be fitted. A second link may contradict it
    # even without a repeated pair of pins from the training examples.
    control = build(False,[15]*5)
    for flag,masks in CATALOG:
        m = list(masks)
        if m==[15]*5:
            continue
        graph = build(flag,m)
        bad = next(i for i in range(4) if not (m[0]>>i)&1)
        clamp = [bad//2,2+bad%2]
        link = [pair(0)]
        words = [[],clamp,link,clamp+link]
        observed = [graph.run(w+[88])[-1] for w in words]
        require(observed==[1,1,1,0],'joint')
        require([control.run(w+[88])[-1] for w in words]==[1]*4,'collision')
        r.append(dict(graph=digest(graph.dump().encode()),masks=m,measured=observed,
                      words=words,actions=costs(words)['actions'],ops=len(graph.ops)))
    words = [[0,5,pair(0,i,j),pair(0,k,j)] for i,j,k in permutations(range(3))]
    z = design(compile_bits(CATALOG),words)
    require(words[0]==conflict(0) and not z[0,2:34].any() and z[0,34:].all(),'conflict')
    # Revealed known unflipped structure and both actual rates. Further measurements
    # cannot improve the posterior squared loss of a known forecast of p.
    return dict(reference_count=len(r),witness=r,universal=words[0],
                law_counts=[int(z[0,:2].sum()),int(z[0,2:34].sum()),int(z[0,34:].sum())],
                known_stop=dict(quality=1,maximum_improvement=0,extra_action_cost=.001),
                cpu=process_time()-start)


if __name__=='__main__':
    from .records import pack,path
    if not path('witness').exists():
        d = record()
        commit_once(path('witness'),pack(d))
        print(d['reference_count'],d['law_counts'],d['cpu'])
