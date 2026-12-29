"""Exploratory calibration of exported affine responses across investigations."""
from allocate_balance import *
from swm2.v3gpu.calibration import observe,Calibration,CalibratedExport


def acquire(i):
    bank,axis=load(CACHE,ORIGIN_ALLOC,i)
    tasks,targets,_=worlds(ORIGIN_ALLOC,i)
    m,samples=observe(bank,tasks)
    return bank,axis,m,samples,targets


class Compared:
    def __init__(self,variants):
        self.variants={k:CalibratedExport(v) for k,v in variants.items()}
        self.history=[]

    def __call__(self,offers,programs,ops,a,b,prob,pred,winner):
        args=offers,programs,ops,a,b,prob,pred,winner
        plain=Quantiles()(*args)
        def summary(weight):
            idx=torch.searchsorted(weight.cumsum(0),(torch.arange(8)+.5)/8).clamp(max=len(weight)-1)
            return dict(scale=float(a[idx].abs().mean()),offset=float(b[idx].mean()),
                        peak=float(weight.max()),distinct=len({programs[j//125].tree for j in idx.tolist()}))
        # A parallel evaluator scores the other export choices. Neither
        # it nor the deployed export changes the real purchases in this test.
        others={k:v(*args) for k,v in self.variants.items()}
        note={k:summary(v.calibration.condition(prob,a,b)) for k,v in self.variants.items()}
        self.history.append((dict(plain=plain,**others),dict(plain=summary(prob),**note)))
        return others['local']


def one(i,archive,raw):
    start=time.process_time()
    bank,axis,m,samples,targets=archive[i]
    # Other histories are information available only to a transfer control.
    variants=dict(local=Calibration.fit(samples),
                  others=Calibration.fit([q for j,v in archive.items() if j!=i for q in v[3]]),
                  neutral=Calibration(torch.zeros(2),torch.full((2,),.3)),
                  repeated=Calibration.fit(samples[:2]*4))
    costs=[]
    for (x,y),row in zip(targets,raw['rows']):
        ref=row.get('extension',row)
        comp=Compared(variants)
        p=F.Explore(axis,carry=True,routing=Repair(m,True),exporter=comp,inquire=Ask('product'))
        h=host(x,y)
        art,tr,s=r.E.research_episode(bank,h,4,None,policy=p)
        assert s['fits']==284192 and [v['row'] for v in tr]==ref['ids']
        assert [[v['forecast'],v['alternative'],v['error']] for v in tr]==ref['trace']
        assert comp.history[-1][0]['local'] is art
        grades={k:[] for k in comp.history[0][0]}
        for t,(objects,note) in enumerate(comp.history):
            fresh=A.Host(h.X[:8+t].clone(),h.y[:8+t].clone(),x[:0],None)
            for k,v in objects.items():
                z=r.E.deploy(v,fresh,None,None,x[56:])
                grades[k].append(float((z-y[56:]).square().mean()))
        assert grades['plain']==ref['loss']
        costs.append(dict(ids=ref['ids'],loss=grades,
                          summary={str(t):comp.history[t][1] for t in (3,4)}))
    return dict(i=i,center=variants['local'].center.tolist(),spread=variants['local'].spread.tolist(),
                rows=costs,cpu=time.process_time()-start)


if __name__=='__main__':
    t=time.process_time()
    raw=read([BASE/'allocate.jsonl'])
    archive={i:acquire(i) for i in range(16)}
    spent=time.process_time()-t
    for i in range(16):
        print(json.dumps(dict(**one(i,archive,raw[i]),practice_cpu_total=spent),
                         allow_nan=False,separators=(',',':')),flush=True)
