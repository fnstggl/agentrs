"""Adversarial checks using only the archived delayed and service purchases."""
import copy
import itertools
import unittest
from collections import Counter

import numpy as np
import torch

if __package__:
    from . import read_lifecycle as r
else:
    import read_lifecycle as r


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.reader=r.Reader(r.HERE,r.HERE.parent/'work/.cache/fares/prior')

    def test_exposures(self):
        t=r.late_archive(r.HERE,'delay')[3]
        g,k=t['g'],t['k']
        r.histories(g,k,t)
        for key in ('primary','neutral'):
            corrupt=copy.deepcopy(t)
            corrupt[key]['events'][16]['before']='0'*64
            with self.assertRaises(ValueError):
                r.histories(g,k,corrupt)
        for n in (24,32):
            replay=r.exposure(t,'replay',n)
            self.assertEqual(replay['y'][16:],replay['y'][:n-16])
            self.assertEqual(replay['x'][16:],replay['x'][:n-16])
        a=r.exposure(t,'mutate',32)
        b=r.exposure(t,'reopen',32)
        self.assertEqual(a['y'][:31],b['y'][:31])
        self.assertEqual((abs(a['y'][31])-abs(b['y'][31]))%9,4)

    def test_pair_ceiling(self):
        # Two equally frequent routes. Try every allowed common integer
        # value at each one, with separately fitted signs on the two tasks.
        z=np.array([[-1,-11],[-8,-13]])
        best=0
        for p in itertools.product(range(17),repeat=2):
            m=np.array(p)
            best=max(best,int(np.maximum((4-r.losses(z,m)).sum(1),
                                         (4-r.losses(z,-m)).sum(1)).sum()))
        self.assertEqual(r.ceiling(np.tile(z,(1,256))),best*256)

    def test_increment(self):
        t=r.archive(r.HERE,'buy-rival')[3]
        service=r.archive(r.HERE,'service')[3]['arms']['increment']
        def update(n,s,row):
            return r.transition(self.reader,0,'increment',t['x'][:n],t['y'][:n],s,row,Counter())
        prior=update(4,None,service['4'])
        update(8,prior,service['8'])
        wrong=copy.deepcopy(prior)
        wrong[1][0]+=1
        with self.assertRaises(ValueError):update(8,wrong,service['8'])
        for field in ('loss','old_ticks','action','new','previous','bytes','input'):
            row=copy.deepcopy(service['8'])
            row['work'][field]=None
            with self.assertRaises(ValueError):update(8,prior,row)
        r.running([],service['4'])
        invalid=copy.deepcopy(service['4'])
        invalid['cumulative']['cpu']+=.1
        with self.assertRaises(ValueError):r.running([],invalid)

    def test_frozen_bytes(self):
        p=r.late_archive(r.HERE,'delay')[4]
        row=r.late_archive(r.HERE,'late')[4]
        tests,answer,_=r.histories(p['g'],p['k'],p)
        t=r.exposure(p,'frozen',32)
        item=row['rows']['32']['frozen']
        self.reader.check(t,32,item['body'],item['marks'],tests,answer)
        for section,field in (('body','raw'),('marks','head'),('marks','prefix'),
                              ('marks','features'),('marks','ok')):
            bad=copy.deepcopy(item)
            bad[section][field]='changed'
            with self.assertRaises(ValueError):
                self.reader.check(t,32,bad['body'],bad['marks'],tests,answer)


if __name__=='__main__':
    unittest.main()
