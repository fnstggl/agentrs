import json,time
from host import bind,row,test,passive
from policy import *

def prepare(seed):
    rng=Random(3000+seed)
    task=('join','stack','align','product','pair')[seed%5]
    f=bind(task,rng.sample(range(6),6))
    w=[(1,)*6]+passive(2000+seed,7,[(1,)*6])
    y=list(map(f,w))
    e=Editor()
    e.observe(w,y)
    gs,z,t=e.build(width=10)
    qs,target,n=test(f,9000+seed,20)
    # One payment can only refit the current shortlist in these teacher branches.
    # Actual episodes regrow the graph after the observation.
    responses=eval_many(gs,qs)
    hits=(responses==np.array(target)).mean(1)
    o,b=options(e,13000+seed)
    p,phi=information(e,gs,t,o)
    base=(eval_many(gs,w)!=np.asarray(y)).sum(1)
    h1=np.asarray(list(map(f,o)))
    errors=base[:,None]+(p!=h1)
    winner=(errors+.01*np.asarray([size(g) for g in gs])[:,None]).argmin(0)
    benefit=hits[winner]-hits[0]
    return z,hits,phi,benefit,dict(task=task,queries=n+len(o)+8,work=dict(e.bill),offers=dict(b),gains=benefit.tolist(),index=winner.tolist())

def fit(a):
    def center(m):return m-m.mean(0)
    x,y=[np.concatenate([center(r[j]) for r in a]) for j in (0,1)]
    return np.linalg.solve(x.T@x+.2*np.eye(x.shape[1]),x.T@y)
def evaluate(a,w):
    return [float(np.mean([y[int((x@w).argmax())] for x,y in a])),
            float(np.mean([y[0] for x,y in a]))]
if __name__=='__main__':
    t=time.process_time()
    data=[prepare(i) for i in range(200)]
    result={'records':[r[4] for r in data]}
    for i,label in ((0,'which'),(2,'buy')):
        a=[r[i:i+2] for r in data]
        w=fit(a[:160])
        result[label]=w.tolist()
        result[label+'Validation']=evaluate(a[160:],w)
    result['cpu']=time.process_time()-t
    print(json.dumps(result,separators=(',',':')))
