from lab.antichain import *
from lab.freight import *
from lab.freight_host import world
from collections import defaultdict
scores=defaultdict(list)
for seed in range(8):
    prior,*_=transfer(seed)
    cases,first,*_=world(seed)
    cs,*_=practice(lambda j:int(cases['keep'][j]))
    for name,y in cases.items():
        for mode in ['active','cover','proof']:
            rows=[(j,int(y[j])) for j in first]
            s=consistent(cs,rows)
            state=[]
            for t in range(8,32):
                j,_=propose(s,prior,mode)
                if j is None:j=next(i for i in range(256) if i not in dict(rows))
                rows.append((j,int(y[j])))
                s.observe(j,int(y[j]^y[0]))
                if t not in (15,31):continue
                if t==15:
                    classes,free=classify(s)
                    raw=compile_body(classes)
                h=fresh(raw,rows)
                z=np.array(h)[address(raw)]
                state.extend((int(sum(z!=y)),int(sum(s.hi&~s.lo))))
            scores[name,mode].append(state)
for k,a in scores.items():print(k,np.mean(a,axis=0))
