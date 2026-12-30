from lab.contour import *
from lab.contour_host import *
import time
for seed in range(1400,1406):
    cal,job=history(seed)
    T,log=teach(cal,[job(j,k)[:2] for j,k in enumerate(('keep','second'))])
    print(seed,[q['tree'] for q in log],[q['ok'] for q in log],len(T),flush=True)
    if len(T)<2:continue
    terms,n,cuts=catalog(T)
    print(n,len(cuts),terms)
    for k in KINDS:
        data,f,(a,b,c)=job(7,k)
        z=time.process_time()
        t,X,Y,h,m,S=acquire(T,terms,(0,a,b),data,f)
        u=fit(t,T,X[:16],Y[:16])
        print(k,t,S,m,sum((10-y if u else y)==f(x) for x in questions(seed,7) for y in [eval1(t,x,T)]), round(time.process_time()-z,3),flush=True)
