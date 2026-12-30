"""Independent algebraic route and deployment audit. No learner imports."""
import numpy as np
from pathlib import Path
import sys,json

def terms(h):
    i,j=h['i'],h['j']
    ab=[*range(i),*range(j+1,6)]
    ba=[*range(3,j+1),*range(i,3)]
    old=[[0,1,2],[3,4,5]]
    d=dict(keep=old,invert=old,bridge=old+[ab+[6]],chain=old+[ab+[6,7]],
           weave=old+[[0,6,5],[3,7,2]],move=[[0,1,5],old[1]],**{'return':old+[ab+[6],ba+[7]]})
    return {k:sorted(sum(1<<h['order'].index(x) for x in p) for p in ps) for k,ps in d.items()}

def path(x,body):
    s=0
    for i,t in enumerate(body):
        s=t[s][(x>>(7-i))&1]
    return s

def verify(h):
    masks=terms(h)
    def f(p):return np.array([int(any(j&m==m for m in p)) for j in range(256)])
    prior=f(masks['keep'])
    assert all(prior[i]==y for i,y in h['calibration'])
    pre=None
    for name,j in h['jobs'].items():
        assert j['base']==masks['keep']
        y=f(masks[name])
        changed=y!=prior
        assert changed.sum()==j['different']
        live=j['rows']['active']
        if pre is None:pre=[x for x,t in live[:8]]
        held=np.ones(256,bool)
        for rows in j['rows'].values():
            assert len(dict(rows))==len(rows)<=32 and [x for x,t in rows[:8]]==pre
            for x,t in rows:
                assert t==(y[x]^(name=='invert'))
                held[x]=False
        assert held.sum()==j['den']
        body=json.loads(j['body'])
        ids=np.array([path(x,body) for x in range(256)])
        cost=0
        for b in range(ids.max()+1):
            loc=y[ids==b]
            assert len(loc)
            cost+=min(int(sum(loc)),int(len(loc)-sum(loc)))
        assert cost==j['unavoidable']
        # Compute all forced vectors from the raw positive and negative
        # closures. Donor causes have individually been checked or released.
        def limits(n):
            pos=[x for x,b in live[:n] if y[x]]
            neg=[x for x,b in live[:n] if not y[x]]
            lo=f(pos)
            hi=np.array([not any(x&z==x for z in neg) for x in range(256)])
            assert (lo<=y).all() and (hi>=y).all()
            return lo,hi
        lo,hi=limits(16)
        assert len(set(ids[lo==1]))==len(set(ids[~hi]))==1
        assert len(set(ids))==sum(hi!=lo)+2==j['heads']
        assert len(live)==32 or np.array_equal(*limits(32))
        # Validate logged bounds at every actual split after inherited checks.
        for q,entry in enumerate(j['log'],8):
            x=live[q][0]
            if entry[0]=='check':
                assert x in j['base']
            else:
                l,u=limits(q)
                assert not l[x] and u[x]
                free=np.flatnonzero(l!=u)
                assert entry[1]==sum(free&x==free)
                assert entry[2]==sum(free&x==x)
        pos=[x for x,t in live[:16] if y[x] and not prior[x]]
        assert j['witness']==pos and bool(pos)==bool(j['patch'])
        def score(v):
            miss=v!=y
            return [int(sum(miss&held)),int(sum(miss)),int(sum(miss&changed))]
        for n in [16,32]:
            z=str(n)
            expected=limits(n)[0]
            for arm in ['active','cold','raw','restore']:
                assert score(expected)==j['scores'][arm+z],(h['seed'],name,arm,z)
            cut=expected.copy()
            if pos:
                row,bit,before=j['patch']
                assert body[-1][row][bit]==before
                for x in range(256):
                    if x%2==bit and path(x,body[:-1])==row:cut[x]=0
                assert cut[pos[0]]==0
            assert score(cut)==j['scores']['cut'+z]
            for arm,geom in [('old',prior),('point',f(j['terms']))]:
                head=[]
                for s in [0,1]:
                    a=[y[x]^(name=='invert') for x,_ in live[:n] if geom[x]==s]
                    head.append(int(2*sum(a)>len(a))^(name=='invert'))
                assert score(np.array(head)[geom])==j['scores'][arm+z]
            assert score(lo)==j['scores']['replay'+z]

def report(hist):
    samples=np.random.default_rng(3751).integers(len(hist),size=(20000,len(hist)))
    def ci(x):
        return [round(float(a)*100,4) for a in [x.mean(),*np.quantile(x[samples].mean(1),[.025,.975])]]
    ans={}
    for k in [*hist[0]['jobs'],'primary']:
        keys=['bridge','return','weave','chain'] if k=='primary' else [k]
        batches=[[h['jobs'][i] for i in keys] for h in hist]
        jobs=sum(batches,[])
        scores={a:np.array([np.mean([1-j['scores'][a][0]/j['den'] for j in g]) for g in batches])
                for a in jobs[0]['scores']}
        changed=sum(j['different'] for j in jobs)
        ans[k]=dict(accuracy={a:ci(x)[0] for a,x in scores.items()},
            gap={a:ci(scores['active'+a[-2:]]-x) for a,x in scores.items()},
            exact={a:sum(j['scores'][a][1]==0 for j in jobs) for a in scores},
            changed=changed,changed_miss={a:sum(j['scores'][a][2] for j in jobs) for a in scores},
            n=len(jobs),checked=sum(j['den'] for j in jobs),witness=sum(bool(j['witness']) for j in jobs),
            unavoidable=sum(j['unavoidable'] for j in jobs),heads=np.mean([j['heads'] for j in jobs]),
            size=np.mean([j['bytes'] for j in jobs],axis=0).tolist(),
            paid={a:np.mean([len(j['rows'][a]) for j in jobs]) for a in jobs[0]['rows']})
    jobs=[j for h in hist for j in h['jobs'].values()]
    ans['total']=dict(vm=sum(j['vm'] for j in jobs),practice=sum(h['calls'] for h in hist),
        commissioning=sum(len(h['calibration']) for h in hist),active=sum(len(j['rows']['active']) for j in jobs),
        diagnostic_time={a:sum(j['cost'][a][0] for j in jobs) for a in jobs[0]['cost']})
    return ans
if __name__=='__main__':
    hist=[]
    for seed in range(87110,87142):
        h=json.loads((Path(sys.argv[1])/f'{seed}.json').read_text())
        assert h['seed']==seed
        verify(h)
        hist.append(h)
    print(json.dumps(report(hist),sort_keys=True,indent=2))
