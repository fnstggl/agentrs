from lab.rays import *
from lab.quotient import learn,meet
from lab.optics_host import make
def test(seed):
    a,pre,cases,_=make(seed)
    g=meet(*learn(a)[0])
    for name,y in cases.items():
        r=Region(g)
        q=pre.copy()
        for i in pre:assert r.add(i,int(y[i]^y[0]))
        curve=[]
        while len(q)<80:
            if len(q) in (16,32):
                p=compile_affine(g,(r.solution(),int(y[0])))
                curve.append((len(q),sum(p.run([i])[0]!=t for i,t in enumerate(y))))
            v=r.propose()
            if v is None:break
            j,*_=v
            q.append(j)
            assert r.add(j,int(y[j]^y[0]))
        print(seed,name,len(q),curve,r.pairs)
for i in [300,301]:test(i)
