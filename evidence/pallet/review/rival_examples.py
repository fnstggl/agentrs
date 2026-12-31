import random,json,time,resource
if __package__:
    from . import rival
else:
    import rival
from itertools import product

def generate(seed,mode):
    r=random.Random(seed)
    rows=[rival.DEFAULT.copy()]
    bounds=[v for v in product(range(3),repeat=3)if 0 in v]
    for i in range(11):
        b=r.choice(bounds)
        t=[r.randrange(3,6) for _ in range(3)]
        keys=[r.randrange(1,3),r.randrange(1,3)]
        rows.append(list(b)+t+(keys if mode==3 else [0,0]) if mode>=2 else [0]*3+[max(t)]*3+[0,0] if mode==1 else rival.DEFAULT.copy())
    return rows,r.randrange(-2,3)if mode else seed%2

def run(rows,w,d=0):
    H=[0]*7;A=[0]*7;result=[]
    for c in w:
        b,t=rows[c//10][:3],rows[c//10][3:6]
        i,u=rows[c//10][-2:]
        if c&1:b,t=b[::-1],t[::-1]
        L=(c%10)//2
        q=max(H[L+k]-b[k]+int(i*A[L+k]>0 and i!=A[L+k]) for k in range(3))
        for k in range(3):
            H[L+k]=q+t[k];A[L+k]=u
        result.append(q+max(t)+d)
    return result

def markers():
    # Independent of the active buyer. Fixed parity links in seven supplies.
    edges=[(1,1),(1,9),(9,1),(1,10),(10,1),(1,11),(11,1)]
    return [[10,10*j+4,18,8,10*u+4,10*v]
            for j,(u,v) in enumerate(edges,2)]


def linear(spec):
    return [rival.DEFAULT]+spec[1] if spec[0] else [rival.DEFAULT]*12


def fixed(s):
    rng=random.Random(s)
    return (rival.OPEN+[rival.gauge(i)[:5]+[rng.randrange(120)] for i in range(1,12)]
            +markers()+[[rng.randrange(120)for _ in range(6)]for _ in range(12)])


def audit():
    from collections import Counter
    times={}
    report={}
    def clock(name,fn,*args):
        tic=time.process_time()
        v=fn(*args)
        t=time.process_time()-tic
        times[name]=max(t,times.get(name,0))
        return v
    for policy,seeds,modes in [('active',range(13807,13814),(2,3,1,0)),
                               ('fixed',range(148,168),(2,3))]:
        for mode in modes:
            for s in seeds:
                truth,d=generate(s,mode)
                if policy=='fixed':
                    x=fixed(s)
                    y=[run(truth,a,d) for a in x]
                else:
                    result=clock('buyer',rival.buyer,lambda w:run(truth,w,d))
                    x,y=result['x'],result['y']
                    assert x[:2]==rival.OPEN and len(x)==len(y)==len(result['events'])==32
                    for j,f in enumerate(result['events']):
                        assert f['before']==rival._hash([x[:j],y[:j],x[j]])
                    assert len(json.dumps(result))<50000
                for cap in (16,32):
                    spec,work=clock('fit'+str(cap),rival.solve,x[:cap],y[:cap])
                    json.dumps([spec,work])
                    key='-'.join(map(str,[policy,mode,cap]))
                    c=report.setdefault(key,Counter())
                    c['tests']+=1
                    if spec is None:
                        c['skips']+=1
                        continue
                    chosen=linear(spec)
                    assert [run(chosen,w,d) for w in x[:cap]]==y[:cap]
                    inequivalent=any(run(truth,w)!=run(chosen,w) for w in rival._pairs())
                    assert not (inequivalent and work.get('certified'))
                    if policy=='fixed' and cap==32:
                        assert work['unions']==21
                    c['matches']+=int(not inequivalent)
                    c['certified']+=int(work.get('certified',False))
                    c['enumerated']+=int(work.get('fully_listed',False))
                    c['max_factor']=max(work.get('max_cells',0),c['max_factor'])
                    c['max_checked']=max(work.get('checked_orders',0),c['max_checked'])
                    if policy=='active':
                        c['max_probe_steps']=max(result['work'].get('trials',0),c['max_probe_steps'])
    times['peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report,times


if __name__=='__main__':
    import sys
    evidence,cost=audit()
    print(json.dumps(evidence,sort_keys=True,separators=(',',':')))
    print(json.dumps(cost,sort_keys=True),file=sys.stderr)
