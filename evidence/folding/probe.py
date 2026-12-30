from lab.fold_host import install,task
from lab.fold import collect,learn,leaves,eval1
from random import Random
import time
for seed in [2201,2202,2203]:
    f,X,p,t,_,_=install(seed)
    T=learn(f)
    for k in ['keep','peak','cascade','twin','hidden','missing']:
        d,ask,_=task(seed,k)
        z=time.process_time()
        a,B,U,Y,L,b=collect(T,d,X,p,t,ask)
        rng=Random(seed)
        score=sum(eval1(a,x,T)==ask(x) for x in [[rng.randrange(11) for j in range(64)] for _ in range(256)])
        print(seed,k,a,len(B),[l[1] for l in L],b,score,round(time.process_time()-z,3),flush=True)
