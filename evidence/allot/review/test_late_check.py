import unittest
from collections import Counter
from copy import deepcopy
from itertools import product
import numpy as np
if __package__:
    from . import late_check as d, late_ceiling as c
else:
    import late_check as d, late_ceiling as c


class LateTests(unittest.TestCase):
    def test_repeated_requests(self):
        late,neutral=d.schedule(True),d.schedule(False)
        self.assertEqual(late[:24],neutral[:24])
        self.assertEqual(late[24:],[z[::-1] for z in neutral[24:]])
        self.assertEqual(d.a.tariff(late+neutral[24:])['actions'],498)
        # Three mutually disjoint signal assignments, each a possible first failure.
        for flags in product((0,1),repeat=3):
            jobs=[flags[0]]+[flags[1]]*2+[flags[2]]*3
            req=[1-v for v in jobs]
            slots=[0]*6
            flexible,queue=[d.a.direct(k,d.a.LOW,[[req,slots],[[1]*6,jobs]])
                            for k in ('Flexible','Queue')]
            self.assertEqual(flexible,[sum(jobs)]*2)
            self.assertEqual(queue,[next((i for i,q in enumerate(jobs) if q==0),6),sum(jobs)])

    def test_exchange(self):
        x=d.schedule(True)
        y=[8.]*32
        v=y[:]
        v[24]=11.
        self.assertEqual(d.split_at((x,y),(x,v)),25)
        self.assertEqual(d.branch('exchange',x,y,None,(x,v)),(x,v))
        v[23]=12.
        with self.assertRaises(ValueError):
            d.split_at((x,y),(x,v))
        with self.assertRaises(ValueError):
            d.evidence(x[:16]*2,v,True)

    def test_separate_prices(self):
        ordinary=dict(cpu=.2,wall=.2,kib=5000)
        costly=dict(cpu=31.,wall=31.,kib=5000)
        late=dict(k='Queue',cost=ordinary)
        twin=dict(k='Flexible',cost=costly)
        row=dict(loading=ordinary,branches={arm:dict(cost=ordinary) for arm in d.ARMS})
        passed,cpu,strict=d.charges('exchange',late,late,twin,row)
        self.assertTrue(passed and cpu>30 and not strict)
        self.assertFalse(d.charges('neutral',late,twin,twin,row)[0])
        row['branches']['early']['cost']=costly
        self.assertFalse(d.charges('advance',late,late,twin,row)[0])
        self.assertTrue(d.charges('long',late,late,twin,row)[0])

    def test_bad_membership(self):
        tape=deepcopy(d.a.archive(d.ROOT,'tapes','late')[3])
        x,y=d.paid(tape,True)
        x[24].reverse()
        tape['sha']=d.sha([x,y])
        with self.assertRaises(ValueError):
            d.paid(tape,True)

    def test_bad_snapshot_and_parent(self):
        arrays=np.zeros((2,2,1,45))
        with self.assertRaises(ValueError):
            d.snapshot(arrays,dict(sha='wrong',size=0),None)
        x,y=d.schedule(True),[8.]*32
        row=dict(sha='right',branches=dict(advance=dict(evidence=d.sha([x,y]),parent='wrong')))
        with self.assertRaises(ValueError):
            d.verify_fit('advance',row,(x,y),None,None)

    def test_pareto(self):
        h=np.array([[1,9,9],[1,1,9],[2,1,9],[9,9,9]],dtype='u1')
        z=np.pad(h,((0,0),(0,6)),constant_values=9)
        masks,ids=c.maximal(z,{1,2})
        self.assertEqual(set(ids),{1,2})
        self.assertEqual(set(masks[1]),{2,3})
        self.assertEqual(set(masks[2]),{0,1})

    def test_disjoint_targets(self):
        # Nine matched counts fit a shared code perfectly, including decreasing heads.
        paired=Counter((x,8-x) for x in range(9))
        self.assertEqual(c.optimum(paired,370000)['best'],18)
        # Ten distinct pairs cannot all be bilaterally hit on nine codes.
        paired[0,0]=1
        self.assertEqual(c.optimum(paired,370000)['best'],19)


if __name__=='__main__':
    unittest.main()
