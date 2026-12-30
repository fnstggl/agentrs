"""Conventional switch traversal tests and pilot fault injections."""
import math
import unittest
from copy import deepcopy
import numpy as np

if __package__:
    from . import integer as review
    from ..binary import snap_search,enumerate_profiles,scale_test
else:
    import integer as review
    from binary import snap_search,enumerate_profiles,scale_test


class Traversal(unittest.TestCase):
    def test_anchors(self):
        columns = np.tile([[0],[1]],(1,468))
        y = np.array([0,1000])
        stats = {}
        snap_search(columns,y,stats)
        self.assertFalse(stats['capped'])
        self.assertEqual(stats['profiles'],57)
        self.assertEqual(stats['worlds'],math.comb(468,8)*8**8)
        total,calls,profiles,_ = enumerate_profiles(columns,y,budget=1)
        self.assertEqual((total,calls,profiles),(None,1,[]))

    def test_factorized_identity(self):
        # Eight distinct required patterns force exactly one atom per group.
        # The doubled normalization is infeasible since gain 14 exceeds 8.
        columns = np.vstack([np.zeros(468,int),np.ones(468,int),
                             np.eye(8,dtype=int)[:,np.arange(468)%8]])
        weights = np.array([1,1,2,3,4,5,7,7])
        y = np.rint(1000*(columns[:,:8]@weights)/weights.sum()).astype(int)
        stats = {}
        profiles,groups = snap_search(columns,y,stats)
        self.assertEqual((len(profiles),profiles[0][0]),(1,int(weights.sum())))
        self.assertEqual(stats['worlds'],math.prod(len(g) for g in groups))
        self.assertFalse(stats['capped'])

    def test_half_even(self):
        for d in (8,16,32,64,128,519,1000,1001,1472):
            reachable = np.unique([round(1000*k/d) for k in range(d+1)])
            inferred = scale_test(reachable,d,d)[d]
            self.assertEqual([round(1000*k/d) for k in inferred],reachable.tolist())


class Records(unittest.TestCase):
    def test_damage(self):
        base,out,_ = review.dataset()
        review.inspect(base[1],out[1])
        for i,path,val,msg in [
                (1,('group',),9,'membership'),
                (1,('stats','16','acquisition'),0,'purchase work'),
                (1,('stats','16','words'),1,'price'),
                (1,('stats','16','branches'),9001,'limits'),
                (1,('stats','32','worlds'),865,'complete profiles'),
                (1,('specs','32'),[[568,1]],'representative'),
                (1,('caps','32','outputs','16',0),'','deploy'),
                (1,('caps','16','score','16'),999,'endpoint'),
                (3,('stats','16','slide_hits'),1,'beam work'),
                (3,('specs','16'),[[568,1]],'fallback fit')]:
            with self.subTest(path=path):
                changed = deepcopy(out[i])
                target = changed
                for k in path[:-1]:
                    target = target[k]
                target[path[-1]] = val
                with self.assertRaisesRegex(ValueError,msg):
                    review.inspect(base[i],changed)


if __name__=='__main__':
    unittest.main()
