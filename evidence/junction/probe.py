from .physics import *
from circuits.laws import learn
from lab.junction import *
import json

def screen(h,k):
    edges,ports=draw(h,k)
    idx=np.random.default_rng(h+1).permutation(len(SETTINGS))[:12]
    x=SETTINGS[idx]
    c=np.arange(len(x))%3
    y=bare(edges,x)[np.arange(len(x)),c].round(10)
    for n in (8,10,12):
        w=Counter()
        m=recover(x[:n],c[:n],y[:n],w)
        actual=bare(edges,SETTINGS)
        good=[z for z in m if np.max(abs(numbers(z,SETTINGS)-actual))<1e-7]
        stats=dict(seed=h,kind=k,n=n,models=len(m),good=len(good),work=w)
        if good:
            z=good[0]
            a,inc=factor(z)
            stats.update(groups=len(inc),inc=inc)
            if n==12 and len(inc)==3:
                laws,_=learn()
                xx=grid()[::37]
                ys=loaded(edges,ports,xx)
                for raw in (True,False):
                    p=library(5)
                    v,b=forecasts(laws,p,assembly(z,xx,raw))
                    errors=np.max(abs(v-ys),1)
                    stats[str(raw)]=[len(p),float(np.min(errors)),p[errors.argmin()]]
        print(json.dumps(stats),flush=True)
if __name__=='__main__':
    for k in LAYOUTS:screen(612,k)
