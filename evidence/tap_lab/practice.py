import time,json
import numpy as np
from learner import Search,fragment,sample_words,features,resolution
from source import family,rows

def practice(seed):
    src=family(seed,True)
    f=src[['mixed','cascade','misleading'][seed%3]]
    demo=rows(5000+seed,16)
    u,_=fragment(demo,src['donor'](demo))
    start=rows(6000+seed,8)
    s=Search(u)
    s.observe(start,f(start))
    s.grow(4)
    qs=sample_words(7000+seed,24,start)
    proxy=sample_words(8000+seed,32,start+qs)
    ev=rows(9000+seed,64,start+qs+proxy)
    b=s.top(32)
    p,t,x=features(b,qs,proxy)
    _,future,_=features(b,qs,ev)
    y=resolution(b,p,future,f(qs),f(ev))
    return x-x.mean(0),y-y.mean(),s.work

if __name__=='__main__':
    t=time.process_time()
    train=[practice(i) for i in range(320)]
    x,y,work=map(np.asarray,zip(*train))
    a=x[:256].reshape(-1,x.shape[-1])
    v=np.linalg.solve(a.T@a+.05*np.eye(x.shape[-1]),a.T@y[:256].reshape(-1))
    z=x[256:]
    report=dict(weights=v.tolist(),practice=256,validation=64,opportunities=int(np.sum(y.ptp(1)>0)) if hasattr(y,'ptp') else int(np.sum(np.ptp(y,1)>0)),
                per_history=[dict(bill=int(w),centered_gain=out.tolist()) for w,out in zip(work,y)],
                mean_centered=[float(y[256:][np.arange(len(z)),j].mean()) for j in ((z@v).argmax(1),z[:,:,0].argmax(1),np.zeros(len(z),int))],
                cpu=time.process_time()-t)
    print(json.dumps(report,separators=(',',':')))
