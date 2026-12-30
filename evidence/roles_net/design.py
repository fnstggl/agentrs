from lab.network_roles import *
from lab.freight_host import world
from lab.antichain import practice
from collections import defaultdict
h,_=ingest(practice_files())
print(h)
for feature in ['full','flat','dormant']:
 for mode in ['balanced','mass','find','reduce']:
    err=defaultdict(list)
    for seed in range(8):
        cases,first,*_=world(seed)
        base=practice(lambda i:int(cases['keep'][i]))[0]
        w=weight(base,h,feature)
        for key in ['bridge','return','weave','chain']:
            y=cases[key]
            s=consistent(base,[(x,int(y[x])) for x in first])
            scores=[]
            for t in range(8,32):
                if t<16:j,stats=pick(s,w,mode)
                else:j,stats=propose(s,None,'proof')
                if j is not None:s.observe(j,int(y[j]))
                if t in [15,31]:scores.append(int(sum(s.lo!=y)))
            err[key].append(scores)
    print(feature,mode,*[np.sum(v,axis=0).tolist() for v in err.values()],flush=True)
