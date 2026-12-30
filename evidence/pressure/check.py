from lab.pressure_host import *
from lab.chamber import *
import time
for s in range(210,220):
    for k in ['basic','confirm','retry','shared','keep','reverse']:
        before,fn,G,j=instrument(s,k)
        t=time.process_time()
        live,X,Y,L,b=take(s,before,fn,setup(s))
        words=test(s,20)
        z=grade(Y+list(map(fn,words)),before,X+words,k=='reverse')[-20:]
        print(s,k,[q[4] for q in L],sum(q[5][2] for q in L),[len(m[2][0]) for m in live[:2]],(round(float((say(live[0],words)==z).mean()),3) if live else 'empty'),round(time.process_time()-t,3),flush=True)
