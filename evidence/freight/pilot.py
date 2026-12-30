from lab.antichain import *
from lab.freight_host import world
from collections import defaultdict
for mode in ['lower','balance','proof']:
    scores=defaultdict(list)
    for seed in range(8):
        cases,first,*_=world(seed)
        cs,raw,cost=practice(lambda j:int(cases['keep'][j]))
        for name,y in cases.items():
            get=lambda j:int(y[j])
            rows=[(j,get(j)) for j in first]
            s=consistent(cs,rows)
            for k in range(8,32):
                j=s.probe(mode)
                if j is None:j=next(i for i in range(256) if i not in dict(rows))
                rows.append((j,get(j)))
                s.observe(j,get(j)^rows[0][1])
                if k==15:live=induce(s)
            scores[name].append([int(sum(render(v)^(y^y[0]))) for v in (cs,live,induce(s))])
    print(mode,len(raw),{k:np.mean(v,axis=0).tolist() for k,v in scores.items()})
