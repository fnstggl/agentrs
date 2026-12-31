"""Constructed exercise set and replay of the frozen conventional buyer."""
import json
import resource
import time
import numpy as np
from palette.review import active as m


def sample(seed):
    g=np.random.default_rng(seed)
    while True:
        roles=np.stack([g.permutation(np.repeat(np.arange(8),3)) for _ in range(3)],1)
        if np.all(roles!=np.roll(roles,1,axis=1)):
            break
    matrix=np.column_stack((roles,g.integers(2,size=(24,2))))
    return matrix.tolist(),int(g.integers(2))


def display(rules,mode,flip):
    def call(w):
        assert len(w)==8 and all(0<=i<50 and 0<=p<256 for i,p in w)
        last=None
        stack=[]
        output=[]
        for cmd,p in w:
            if cmd<48:
                if cmd>=24:
                    assert len(stack)<5
                    stack.append(last)
                last=(cmd%24,p)
            elif cmd==48:
                last=stack.pop()
            if not mode:
                out=(p>>rules[0])&1
            elif last is None:
                out=p&1
            else:
                a,b,c,s,t=rules[last[0]]
                paint=p if mode==2 else last[1]
                out=((paint>>b)&1)^s if paint>>a&1 else ((paint>>c)&1)^t
            output.append(out^flip)
        return output
    return call


def compare(rules,mode,spec):
    if not mode:
        return dict(same=spec==[mode,rules])
    if not spec[0]:
        return dict(same=False)
    # Exhaust all palette settings at each installation, without a sampled test set.
    actual=display(rules,mode,0)
    forecast=display(spec[1],spec[0],0)
    errors=0
    for k in range(24):
        for start in range(0,256,8):
            w=[[k,start+j] for j in range(8)]
            errors+=sum(a!=b for a,b in zip(actual(w),forecast(w)))
    return dict(same=spec==[mode,rules],timing=spec[0]==mode,
                exact_rows=sum(z==t for z,t in zip(rules,spec[1])),installation_misses=errors)


def trial(rules,mode,flip):
    truth=display(rules,mode,flip)
    start=time.process_time()
    rec=m.active(truth)
    duration=time.process_time()-start
    x,y=rec['x'],rec['y']
    assert x[:2]==m.OPEN and len(x)==len(y)==len(rec['events'])==32
    for j,item in enumerate(rec['events']):
        assert item['before']==m.digest([x[:j],y[:j],x[j]]) and y[j]==truth(x[j])
    result=dict(mode=mode,flip=flip,evidence=m.digest(rec),cpu=duration,work=rec['work'],caps={})
    for cap in (16,32):
        start=time.process_time()
        spec,work=m.solve(x[:cap],y[:cap])
        elapsed=time.process_time()-start
        z=compare(rules,mode,spec)
        exact=bool(work['single'] or all(q['complete'] for q in work['models'].values()))
        count=None if work['single'] or not exact else sum(q['count'] for q in work['models'].values())
        z.update(lock=m.digest([spec,work]),cpu=elapsed,count=count,
                 consistent=work['consistent'],balanced=work.get('balanced'))
        if mode and count==1:
            assert z['same']
        result['caps'][str(cap)]=z
    return result


def main():
    tests={}
    for bit in range(8):
        tests['bit-'+str(bit)]=trial([bit],0,bit%2)
    # The first three were used for engineering. Remaining fixtures follow the freeze.
    for i,g in enumerate([15572,15573,15574]+list(range(209000,209016))):
        rules,h=sample(g)
        tests[str(g)]=trial(rules,1+i%2,h)
    report=dict(tests=tests,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps(report,separators=(',',':'),sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
