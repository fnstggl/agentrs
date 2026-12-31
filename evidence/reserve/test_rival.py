"""Synthetic fixtures and direct matching oracle. No study inputs."""
import itertools
from random import Random
from time import process_time
import unittest
try:
    from . import rival
except ImportError:
    import rival


def fixture(seed,mode):
    gen=Random(920000009+seed)
    jobs=([[gen.randrange(10)] for _ in range(24)] if mode=='single' else
          [list(w) for w in gen.sample(list(itertools.combinations(range(10),2)),24)])
    if mode=='public':
        mode='single'
        jobs=[[i%10] for i in range(24)]
    return dict(kind=mode,jobs=jobs)


def observed(model,session,flip=0):
    chosen=model['jobs']
    excluded=list(range(10)) if model['kind']=='reserve' else [-1]
    matching=[{} for _ in excluded]
    answers=[]
    for label in session:
        if label==0:
            answers.append(flip)
            continue
        new=[]
        for off,previous in zip(excluded,matching):
            local=previous.copy()
            visited={off}
            def assign(role):
                for seat in chosen[role-1]:
                    if seat not in visited:
                        visited.add(seat)
                        if seat not in local or assign(local[seat]):
                            local[seat]=role
                            return True
                return False
            if not assign(label):
                break
            new.append(local)
        admitted=len(new)==len(excluded)
        answers.append(int(admitted)^flip)
        if admitted:
            matching=new
    return answers


def exercise(seed,mode,active=True):
    truth=fixture(seed,mode)
    rng=Random(371000091+seed)
    flip=rng.randrange(2)
    tests=[]
    for j in range(64):
        pool=rng.sample(range(1,25),24 if j%2 else 7)
        z=[rng.choice(pool) for _ in range(24)]
        tests.append((z,observed(truth,z)))
    x,y=[],[]
    logs=[]
    cpu=0
    for n in range(32):
        if n==0:
            w=[0]*14
        elif n==1:
            w=[1]+[0]*13
        elif active:
            begin=process_time()
            w,work=rival.buy(x,y)
            cpu+=process_time()-begin
            assert len(work['p'])==14 and all(0<=p<=1 for p in work['p'])
            assert work['prefix']==n
        else:
            w=[rng.randint(1,24) for _ in range(14)]
        x.append(w)
        y.append(observed(truth,w,flip))
        if n not in (15,31):
            continue
        begin=process_time()
        fit=rival.solve(x,y)
        seconds=process_time()-begin
        def quality(model):
            differences=sum(sum(a!=b for a,b in zip(observed(model,w),t))
                            for w,t in tests)
            return round(1-differences/(64*24),4)
        work=fit['work']
        mistakes=sum(sum(a!=b for a,b in zip(observed(fit,u,flip),v)) for u,v in zip(x,y))
        assert mistakes==work['paid_errors']
        logs.append([round(cpu,4),round(seconds,4),fit['kind'],work['best'],work['exact'],
                     mistakes,quality(fit),quality(work['first'])])
    return logs,x,y


class Check(unittest.TestCase):
    def test_single(self):
        for kind in ('single','public'):
            logs,x,y=exercise(4,kind)
            self.assertTrue(all(row[5]==0 and row[2]=='single' for row in logs))
            result=rival.solve(x,y)
            self.assertEqual(result,rival.solve(x,y))
            self.assertEqual(result['work']['modulo'],int(kind=='public'))

    def test_blind(self):
        for law in ('reserve','fill'):
            logs,x,y=exercise(23,law,False)
            self.assertTrue(all(v[2]==law for v in logs))
            solution=rival.solve(x,y)
            pairs=[tuple(p) for p in solution['jobs']]
            self.assertEqual(len(set(pairs)),24)
            self.assertTrue(all(0<=a<b<10 for a,b in pairs))
            flipped=rival.solve(x,[[1-q for q in row] for row in y])
            self.assertEqual(flipped['jobs'],solution['jobs'])

    def test_adaptive(self):
        for mode in ('reserve','fill'):
            logs,x,y=exercise(3,mode)
            self.assertTrue(all(v[2]==mode for v in logs))
            self.assertEqual(rival.buy(x[:9],y[:9])[0],x[9])

    def test_repetition(self):
        jobs=[list(v) for v in itertools.combinations(range(10),2)][:24]
        # Edge 1=(0,1), edge 2=(0,2), edge 10=(1,2).
        scenario=[1,1,2,10]
        self.assertEqual(observed(dict(kind='fill',jobs=jobs),scenario),[1,1,1,0])
        self.assertEqual(observed(dict(kind='reserve',jobs=jobs),scenario),[1,0,1,0])


if __name__=='__main__':
    unittest.main()
