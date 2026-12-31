"""Disjoint synthetic meter installations for algorithm checks."""
from random import Random

def tree(seed):
    r=Random(seed+12670301)
    rows=list(range(24))
    r.shuffle(rows)
    a=[[0]*24 for i in rows]
    for offset in range(0,24,4):
        base=set(r.sample(range(24),12))
        for j in rows[offset:offset+4]:
            for k in (base-{r.choice(sorted(base))})|{r.choice(sorted(set(rows)-base))}:
                a[j][k]=1
    return a

def apply(s,x,sign=1):
    d=[0]
    a=s.get('matrix')
    for j,v in enumerate(x):
        left=x[j-1] if j else 0
        top=x[j-2] if j>1 else 0
        values=[4+d[-1]-int(v==s.get('glyph'))]
        if a and left and v and a[left-1][v-1]:
            values.append(5+d[-2])
        if a and top and v and left and a[top-1][left-1] and a[v-1][left-1]:
            values.append(8+d[-3])
        d.append(min(values) if s['kind']=='optimal' else values[-1])
    return [sign*(b-a) for a,b in zip(d,d[1:])]

def random_tape(seed,n=32):
    r=Random(seed+4395010)
    return [[0]*28,[1]+[0]*27]+[[r.randint(1,24) for _ in range(28)] for i in range(n-2)]


if __package__:
    from .rival import buy,solve
else:
    from rival import buy,solve
from hashlib import sha256
from time import process_time
from resource import getrusage, RUSAGE_SELF
import json
import unittest


def audit(kind,seed,policy='active'):
    expected={'kind':kind}
    if kind=='key':
        expected['glyph']=17
    elif kind in ('optimal','suffix'):
        expected['matrix']=tree(seed)
    sign=(-1 if seed%2 else 1)
    x=random_tape(seed)[:2]
    y=[apply(expected,q,sign) for q in x]
    purchases=clips=stops=isolated=0
    out=dict(source=kind,seed=seed,policy=policy,sign=sign,fits={})
    r=Random(5130281+seed)
    for n in range(2,33):
        if n in (16,32):
            start=process_time()
            v,w=solve(x,y)
            cpu=process_time()-start
            charged=sum(a!=b for q,u in zip(x,y) for a,b in zip(u,apply(v,q,sign)))
            assert charged==w['paid_miss']
            if 'matrix' in v:
                assert len(v['matrix'])==24 and all(len(row)==24 and sum(row)==12 for row in v['matrix'])
            miss=None if v['kind']!=kind else sum(a!=b for p,q in zip(v.get('matrix',[]),
                      expected.get('matrix',[])) for a,b in zip(p,q))
            out['fits'][str(n)]=dict(kind=v['kind'],cpu=cpu,paid=charged,matrix_errors=miss,
                exact=v==expected,constrained=w['fixed_optimal']+w['fixed_suffix'],
                proxy_models=w['distinct_proxy_models'],posterior_draws=w['compatible'],
                clips=w['clip_events'],fallbacks=w['fallbacks'],cpu_stop=w['cpu_stop'])
        if n==32:
            break
        if policy=='active':
            start=process_time()
            q,info=buy(x,y)
            purchases+=process_time()-start
            clips+=info['clip_events']
            stops+=info['cpu_stop']
            isolated+=info['isolated']
        elif policy=='isolated':
            q=sum(([r.randint(1,24),r.randint(1,24),0] for j in range(9)),[])+[0]
        else:
            q=random_tape(seed)[n]
        assert len(q)==28 and all(type(i) is int and i in range(25) for i in q)
        x.append(q)
        y.append(apply(expected,q,sign))
    out.update(decision_cpu=purchases,isolated=isolated,decision_clips=clips,decision_cpu_stop=stops,
               tape_sha=sha256(json.dumps([x,y],separators=(',',':')).encode()).hexdigest())
    return out


class TestRival(unittest.TestCase):
    def test_openings(self):
        x=random_tape(12)
        y=[[4]*28 for q in x]
        self.assertEqual(solve(x[:16],y[:16])[0],dict(kind='line'))
        with self.assertRaises(ValueError):
            solve(x[:2],y[:3])
        for j in range(1,25):
            key=dict(kind='key',glyph=j)
            replies=[apply(key,w,-1) for w in x[:16]]
            self.assertEqual(solve(x[:16],replies)[0],key)

    def test_active(self):
        for law in ('optimal','suffix'):
            out=audit(law,23)
            self.assertTrue(out['fits']['32']['exact'])
            self.assertEqual(out['fits']['32']['constrained'],576)
            self.assertEqual(out['fits']['16']['paid'],0)

    def test_repeat_and_display(self):
        x=random_tape(39)[:16]
        s=dict(kind='optimal',matrix=tree(39))
        y=[apply(s,q) for q in x]
        z=[apply(s,q,-1) for q in x]
        self.assertEqual(buy(x,y),buy(x,z))
        a,wa=solve(x,y)
        self.assertEqual((a,wa),solve(x,z))
        self.assertEqual(y,[apply(a,q) for q in x])


if __name__=='__main__':
    cases=[audit(law,k) for k in (7,9,11,16,17,23,33,34) for law in ('optimal','suffix')]
    cases+=[audit(law,17) for law in ('line','key')]
    cases+=[audit(law,39,p) for p in ('uniform','isolated') for law in ('optimal','suffix')]
    print(json.dumps(dict(cases=cases,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss),sort_keys=True,indent=1))
