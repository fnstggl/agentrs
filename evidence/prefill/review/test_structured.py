"""Separate synthetic form fixtures with terminal replies only."""
from itertools import product
import json
from math import comb,factorial
from pathlib import Path
from random import Random
import unittest
if __package__:
    from . import structured as s
else:
    import structured as s


def apply(k,a,b):
    return (min(a,b),max(a,b),min(6,a+b),max(0,a-b),abs(a-b),(a+b)//2,6-abs(a-b))[k]


def reply(w,r,mode,x,flip=False,shift=0):
    lines = [[] for _ in range(7)]
    score = x[0]
    for token in x[1:]:
        if token<=6:
            score=token
            continue
        if token>=154:
            j=token-154
            seq=lines[r[j]]
            v = 0
            if seq and mode=='last':
                v=seq[-1]
            elif mode=='total':
                v=min(6,sum(seq))
        else:
            j=token//7-1
            v=token%7
            lines[w[j]].append(v)
        score = apply((j+shift)%7,score,v)
    return 6-score if flip else score


def fixture(rng):
    while True:
        w = rng.choices(range(7),k=21)
        if len(set(w))==7:
            break
    r = [i//3 for i in range(21)]
    rng.shuffle(r)
    return w,r


def validate(w,r,mode,flip=False,shift=0):
    history = []
    def buy(x):
        if len(history)<2:
            assert x==[[1],[1,12]][len(history)]
        else:
            assert 4<=len(x)<=6 and x[0]==0 and 154<=x[-1]<175
            assert x[-2]==(6,0,0,6,0,0,0)[(x[-1]-154)%7]
            assert all(7<=k<154 for k in x[1:-2])
        y=reply(w,r,mode,x,flip,shift)
        history.append((x,y))
        return y
    x,y,d = s.active(buy)
    assert len(d)==len(history)==len(x)==32 and list(zip(x,y))==history
    for word,row in zip(x,d,strict=True):
        if row['stage']=='extend':
            t = r[word[-1]-154]
            assert t==w[row['target']]
            assert row['total']==(mode=='total')
            assert row['target']==max(row['proposals'],key=lambda v:v[3])[0]
            assert len(set(sum(v[-1]) for v in row['proposals']))==1
            for g,i,keys,score,counts in row['proposals']:
                assert score>0 and w[g]==r[i]
                mask=sum(1<<j for j,b in enumerate(keys) if w[b]==r[i])
                assert counts[mask]>0
    return x,y,d


class Design(unittest.TestCase):
    def test_energy(self):
        w=sum((-1)**j*comb(7,j)*(7-j)**21 for j in range(8))
        f=w*factorial(21)//(6**7*factorial(7))
        self.assertEqual(f,15022520701756680706513920000)
        self.assertTrue(7**33<2*f<7**34 and 4**46<f<4**47)

    def test_fixed(self):
        x=s.schedule()
        self.assertEqual(json.loads(Path(__file__).with_name('probes.json').read_text()),x)
        self.assertEqual(len(x),32)
        self.assertEqual(sum(map(len,x)),183)

    def test_groups(self):
        # Every partition of the anchors and every choice of three mean readers.
        for a,b in ((0,0),(0,1),(1,0),(1,1),(1,2)):
            w=[0,a,b]+list(range(7))*2+[1,3,5,6]
            for slots in ((0,0,0),(1,1,1),(2,2,2),(6,6,6),(0,1,2),(0,0,1),(0,4,6)):
                left=list(range(7))*3
                for item in slots:
                    left.remove(item)
                r=[slots[s.MEAN.index(i)] if i in s.MEAN else left.pop() for i in range(21)]
                for mode in ('last','total'):
                    validate(w,r,mode)

    def test_status(self):
        w,r=fixture(Random(482049))
        for flip,shift in product((False,True),range(7)):
            _,_,d=validate(w,r,'none',flip,shift)
            self.assertEqual(d[-1]['stage'],'shift' if shift else 'empty')

    def test_relabel(self):
        rng=Random(609400182)
        for mode in ('last','total'):
            w,r=fixture(rng)
            x,y,d=validate(w,r,mode)
            w2=[(j+4)%7 for j in w]
            r2=[(j+4)%7 for j in r]
            self.assertEqual(validate(w2,r2,mode,True),(x,[6-t for t in y],d))

    def test_mass(self):
        # Six represented slots. At least one of three writers must cover slot six.
        rows=dict.fromkeys(range(6))
        opts={3:{1},4:{0,1},5:{1,4}}
        count=s.extension_count(rows,opts,[3,4])
        expected=[0]*4
        for a,b,c in product((1,6),(0,1,6),(1,4,6)):
            if 6 in (a,b,c):
                expected[int(a==1)+2*int(b==1)]+=1
        self.assertEqual(count,expected)

    def test_unrelated(self):
        rng=Random(69850131)
        for _ in range(50):
            w,r=fixture(rng)
            for mode in ('last','total'):
                validate(w,r,mode,rng.randrange(2))


if __name__=='__main__':
    unittest.main()
