"""Separate synthetic installations, exhaustive behavioral checks and small API tests."""
from hashlib import sha256
from itertools import product
import json
from random import Random
import resource
import time
import unittest
if __package__:
    from .design import design, solve_counted, solve, OPEN
else:
    from design import design, solve_counted, solve, OPEN


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def family(spec):
    mode,wiring=spec
    if mode==0:
        return {(0,1<<wiring[0])}
    routes=set()
    for j in range(3):
        for steps in product((0,1),repeat=5):
            pos=j
            left=right=0
            for k,d in enumerate(steps):
                contact=1<<wiring[6*k+2*pos+d]
                if mode==2 and k<2:
                    left|=contact
                else:
                    right|=contact
                pos=(pos+d)%3
            routes.add((left,right))
    assert len(routes)==96
    return routes


def tick(spec,word):
    mode,wiring=spec
    if mode==0:
        return [int(v>>wiring[0]&1) for v in word]
    old=0
    out=[]
    for mask in word:
        flags=7
        for layer in range(5):
            if layer==2 and mode==2:
                flags,old=old,flags
            nxt=0
            for j in range(3):
                if flags>>j&1:
                    for d in (0,1):
                        if mask>>wiring[6*layer+2*j+d]&1:
                            nxt|=1<<((j+d)%3)
            flags=nxt
        out.append(int(bool(flags)))
    return out


def observe(spec,flip):
    def ask(word):
        assert len(word)==8 and all(type(v) is int and 0<=v<1<<30 for v in word)
        return [v^flip for v in tick(spec,word)]
    return ask


def valid_routes(proved,terms):
    occupied=0
    for a,b in proved:
        if a&b or (a|b)&occupied or (a,b) not in terms:
            return False
        occupied|=a|b
    return True


def fresh(source,seed):
    rng=Random(5110352+seed)
    for i in range(96):
        x=[]
        for j in range(16):
            copy=j and i>=48 and rng.random()<.4
            x.append(x[-1] if copy else rng.randrange(1<<30))
        yield x,tick(source,x)


def engineering(mode,seed):
    r=Random(915313+seed)
    source=[mode,r.sample(range(30),30)]
    terms=family(source)
    flip=r.randrange(2)
    t=time.process_time()
    data=design(observe(source,flip))
    acquire=time.process_time()-t
    assert len(data['x'])==len(data['y'])==len(data['events'])==32
    assert data['x'][:2]==list(OPEN)
    for q in data['events'][2:]:
        assert valid_routes(q['proved'],terms)
        assert q['work']['steps']+q['work']['restarts']==q['work']['evals']
        assert len(q['bank'])==q['work']['restarts']
    result=dict(seed=seed,mode=mode,lock=digest(data),policy=data['work'],
                policy_us=round(1.e6*acquire),fits={})
    for cap in (16,32):
        x=data['x'][:cap]
        y=data['y'][:cap]
        t=time.process_time()
        cold,w=solve_counted(x,y)
        elapsed=time.process_time()-t
        assert cold[0]==mode and sorted(cold[1])==list(range(30))
        cnf=family(cold)
        assert valid_routes(w['proved'],terms) and valid_routes(w['proved'],cnf)
        assert w['steps']+w['restarts']==w['evals']
        errors=sum(a!=b for u,v in zip(x,y)
                   for a,b in zip(observe(cold,flip)(u),v))
        assert errors==w['errors']
        hits=sum(pred==gold for u,v in fresh(source,seed)
                 for pred,gold in zip(tick(cold,u),v))
        assert terms!=cnf or hits==1536
        result['fits'][str(cap)]=dict(routes=w['nroutes'],candidates=w['unresolved'],
            errors=errors,hits=hits,all_words=terms==cnf,shared=len(terms&cnf),
            selection=digest(cold),work=digest(w),scans=w['evals'],cpu_us=round(elapsed*1.e6))
    return result


class TestDesign(unittest.TestCase):
    def test_certificates(self):
        a=[1,list(range(30))]
        b=[2,list(range(30))]
        for mode in (a,b):
            terms=family(mode)
            for l,r in terms:
                self.assertEqual(tick(mode,[l,r])[-1],1)
                for i in range(30):
                    if (l|r)>>i&1:
                        self.assertFalse(tick(mode,[l&~(1<<i),r&~(1<<i)])[-1])
            first=next(iter(terms))
            self.assertFalse(valid_routes([first,first],terms))
            self.assertFalse(valid_routes([(0,0)],terms))
        self.assertEqual(tick(a,[(1<<30)-1]),[1])
        self.assertEqual(tick(b,[(1<<30)-1]),[0])

    def test_all_single_contacts(self):
        for bit in range(30):
            source=[0,[bit]]
            for flip in (0,1):
                t=design(observe(source,flip))
                self.assertEqual(t['x'][:2],list(OPEN))
                self.assertEqual(len(t['x']),32)
                for n in (16,32):
                    self.assertEqual(source,solve(t['x'][:n],t['y'][:n]))

    def test_limits(self):
        d=design(observe([0,[20]],1))
        x,y=d['x'],d['y']
        with self.assertRaises(ValueError):
            solve(x[:12],y[:12])
        x[2][0]-=1
        with self.assertRaises(ValueError):
            solve(x,y)


def series():
    # Seeds 0..7 were used in engineering. Seeds 8..11 follow code freeze.
    runs=[engineering(m,j) for j in range(12) for m in (1,2)]
    summary={}
    for m in (1,2):
        for cut in ('16','32'):
            group=[u['fits'][cut] for u in runs if u['mode']==m]
            summary[f'{m}/{cut}']=dict(exact=sum(x['all_words'] for x in group),
                hits=sum(x['hits'] for x in group),frames=1536*len(group),
                paid_errors=sum(x['errors'] for x in group),max_us=max(x['cpu_us'] for x in group))
    return dict(runs=runs,summary=summary,max_policy_us=max(x['policy_us'] for x in runs),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    print(json.dumps(series(),sort_keys=True,separators=(',',':')))
