"""Engineering witnesses. Test equivalence over reachable states, not a panel."""
import json,unittest
from random import Random
from collections import deque
from lab.graph import Program
from lab.predictive import infer,fit,compile_frozen,states


def step(s,a):
    if a==0:
        return (1,)+s[:-1]
    if a==1:
        return s[1:]+(0,)
    if a==2:
        return s[1:]+s[:1]
    return s[::-1]


def source(w):
    s=(0,)*8
    for a in w:
        s=step(s,a)
    return s[0]


def sample(seed):
    r=Random(seed)
    return [()]+[tuple(r.choices(range(4),k=30)) for _ in range(48)]


def equivalent(p,read):
    seen=set()
    todo=deque([((0,)*8,p.initial)])
    while todo:
        s,z=todo.popleft()
        if (s,z) in seen:
            continue
        seen.add((s,z))
        for a in range(4):
            nz,y=p.step(z,a)
            if y!=read(s):
                return False,len(seen)
            todo.append((step(s,a),nz))
    return True,len(seen)


class FutureTests(unittest.TestCase):
    def test_identify(self):
        g,r=infer(sample(16),source)
        self.assertEqual(len(r['tests']),8)
        self.assertEqual(equivalent(compile_frozen(g,[0,1]+[0]*7),
                                    lambda s:s[0]),(True,256))
        self.assertNotIn('tests',json.loads(g))

    def test_transfer(self):
        g,_=infer(sample(16),source)
        # Exercise each coordinate in a different unseen output device.
        for j in range(8):
            rows=[]
            for w in sample(21)[1:33]:
                s=(0,)*8
                for a in w:
                    s=step(s,a)
                rows.append((w,s[j]))
            for k in (16,32):
                fitted=Program.load(fit(g,rows[:k]))
                self.assertEqual(equivalent(fitted,lambda s:s[j]),(True,256))

    def test_cut(self):
        g,_=infer(sample(16),source)
        original=compile_frozen(g,[0,1]+[0]*7)
        self.assertTrue(equivalent(original,lambda s:s[0])[0])
        obj=json.loads(g)
        obj['edges'][0][2]=[0,0]
        self.assertFalse(equivalent(compile_frozen(json.dumps(obj),[0,1]+[0]*7),
                                    lambda s:s[0])[0])
        self.assertTrue(equivalent(Program.load(original.dump()),lambda s:s[0])[0])

    def test_limits(self):
        self.assertIsNone(infer(sample(16),source,cap=7)[0])
        self.assertIsNone(infer([()],source)[0])
        with self.assertRaises(ValueError):
            infer(sample(16),source,limit=2)
