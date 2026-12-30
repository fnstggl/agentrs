from lab.freight_host import world
from lab.antichain import *
from lab.freight import propose,transfer
from collections import defaultdict
def probe(s,prior):
    i,a,b=s.front()
    if not len(i):return None
    targets=[j for j,t in s.rows if t and not any(c&j==c for c in s.base)]
    p0=np.ones(len(i))
    if not targets:targets=[None]
    for j in targets:
        causes=np.flatnonzero(s.hi&(DOWN[j] if j is not None else ~s.lo))
        w=prior[BITS[causes]]
        p0*=1.-(w@SUB[np.ix_(causes,i)])/w.sum()
    gain=(1.-p0)*(b-1)
    if gain.max()<1e-8:return int(i[np.argmax(a)])
    return int(i[np.argmax(gain)])
scores=defaultdict(list)
for seed in range(8):
    prior,*_=transfer(seed)
    cases,first,*_=world(seed)
    cs,*_=practice(lambda j:int(cases['keep'][j]))
    for name,y in cases.items():
        for mode in ['gain','flat','proof']:
            rows=[(j,int(y[j])) for j in first]
            s=consistent(cs,rows)
            state=[]
            for t in range(8,32):
                j,_=propose(s,prior,'proof')
                if mode!='proof' and t<16 and _ and _[0]!='check':
                    j=probe(s,prior if mode=='gain' else np.ones(9))
                if j is None:j=next(i for i in range(256) if i not in dict(rows))
                rows.append((j,int(y[j])))
                s.observe(j,int(y[j]^y[0]))
                if t not in (15,31):continue
                state.extend((int(sum(s.lo^(y^y[0]))),int(sum(s.hi&~s.lo))))
            scores[name,mode].append(state)
for k,a in scores.items():print(k,np.mean(a,axis=0))
