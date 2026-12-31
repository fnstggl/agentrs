"""Adversarial VM, arithmetic and record fixtures on unrelated synthetic inputs."""
from copy import deepcopy
import json
import unittest
from random import Random

from lab.reservation import build
if __package__:
    from . import bench_check as c
else:
    import bench_check as c

h,r,vm = c.h,c.r,c.vm


class Checks(unittest.TestCase):
    def setUp(self):
        rng = Random(61792)
        self.jobs = [list(v) for v in rng.sample(h.PAIRS,24)]
        self.words = tuple(tuple(rng.randrange(25) for _ in range(24)) for i in range(128))

    def test_generic(self):
        for kind in ('single','reserve','fill'):
            jobs = [[i%10] for i in range(24)] if kind=='single' else self.jobs
            m = vm.released(kind,jobs)
            for edit in ('intact','sham','propagate','spare'):
                raw = build(kind,jobs,edit).dump()
                cost = vm.prove(raw,m,edit)
                self.assertLessEqual(cost['nodes'],256)
                z = vm.execute(raw,self.words)
                if edit in ('intact','sham') or kind=='single' or (kind=='reserve' and edit=='spare'):
                    self.assertEqual(z,h.evaluate(self.words,m))
                elif edit=='spare':
                    self.assertEqual(z,bytes(int(v!=0) for w in self.words for v in w))
                else:
                    self.assertNotEqual(z,h.evaluate(self.words,m))

    def test_bad_claims(self):
        m = vm.released('fill',self.jobs)
        raw = build('fill',self.jobs).dump()
        with self.assertRaises(ValueError):
            vm.released('fill',[self.jobs[0]]+self.jobs[:-1])
        for tag in ('reserve','spare','propagate'):
            with self.assertRaises(ValueError):
                vm.prove(raw,(tag,m[1]) if tag=='reserve' else m,
                         'intact' if tag=='reserve' else tag)
        for effect in ('reset','unused','bench','overflow'):
            d = json.loads(raw)
            nodes = d['nodes']
            if effect=='reset':
                d['initial'][8] = 3
            elif effect=='unused':
                nodes.append(['gather',nodes.index(['input']),[4]])
            elif effect=='bench':
                next(v for v in nodes if v[0]=='gather')[2][24] = 100
            else:
                nodes.append(['constant',2**31-1])
                nodes.append(['combine',len(nodes)-1,len(nodes)-1])
            with self.assertRaises(ValueError):
                vm.prove(r.canonical(d).decode(),m)

    def test_head_and_grades(self):
        self.assertEqual(r.head(bytes([1,1,0,0]),bytes([1,0,1,0])),[0,1])
        self.assertEqual(r.head(bytes([0]),bytes([1])),[1,1])
        s,t = bytes([0,1])*112,bytes([1,0])*112
        u = bytes([0]*1536+[1]*1536)
        y = bytes([1]*3072)
        result = c.grade('sample',s,u,t,y,True)
        self.assertEqual([result[k] for k in ('q','full','subset','inverse')],[.5,1.,0.,.5])
        self.assertEqual(result['unavoidable'],0)
        self.assertEqual(c.grade('sample',s,u,t,y,False)['q'],0.)
        for field in ('head','train','artifact','ok','subset','unavoidable'):
            row = deepcopy(result)
            row[field] = None
            with self.assertRaises(ValueError):
                c.verify(row,result)

    def test_rank_equivalence(self):
        # Two incident jobs at an otherwise isolated degree-two bench.
        edges = [[0,9],[1,9]]+[list(p) for p in h.PAIRS if 9 not in p][:22]
        other = [edges[1],edges[0],*edges[2:]]
        for tag in ('reserve','fill'):
            a,b = (vm.released(tag,g) for g in (edges,other))
            self.assertEqual(h.witness(a,b) is None,tag=='reserve')


if __name__=='__main__':
    unittest.main()
