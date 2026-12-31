"""Exhaustive tiny pools, direct compatibility, ties and blind negative checks."""
import unittest

import numpy as np
import torch

if __package__:
    from . import selection_check as s
else:
    import selection_check as s


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_forced(self):
        qs = [s.grade.action(w) for w in s.grade.fixed()[2:]]
        a,d = s.RULES[571],s.RULES[13300]
        replies = [s.lesson.answers(a,d,q)[1] for q in qs]
        blocks,bill = s.membership(qs,replies)
        actual = {(m,int(i)):v for m,t,v in blocks for i in t}
        # Filter directly on the 16 direct answers. For every surviving
        # approval, simulate all 26,880 eligibility choices over the forks.
        direct = (s.TRUTH[qs[:16]]==np.array(replies[:16])[:,None]).all(axis=0)
        expected = {}
        for i in np.flatnonzero(direct):
            for m in (0,1):
                valid = np.ones(s.G,dtype=bool)
                for (x,z,y),r in zip(s.lesson.ROWS[qs[16:]].tolist(),replies[16:]):
                    if s.TRUTH[x,i]:
                        prediction = ~s.TRUTH[y,i]
                    else:
                        prediction = s.TRUTH[x]&s.TRUTH[z,i]&(s.TRUTH[z] if m else True)
                    valid &= prediction==r
                if valid.any():
                    expected[m,int(i)] = np.flatnonzero(valid)
        self.assertIn(13300,expected[1,571])
        self.assertEqual(set(expected),set(actual))
        for k,v in actual.items():
            np.testing.assert_array_equal(v,expected[k])
        self.assertEqual(sum(map(len,actual.values())),bill['count'])
        self.assertEqual(s.membership([0,0],[0,1])[1]['count'],0)

    def test_lex(self):
        blocks = [(m,np.array([1,5,29,53,91,200,1174,11112,24000]),np.arange(12))
                  for m in (1,0)]
        for values in ([0]*225,[0]*224+[1],[(i%3-1)*10**12 for i in range(225)]):
            ranked,ties,_ = s.select(blocks,values)
            exhaustive = []
            for m,owners,choices in blocks:
                for a in owners:
                    for d in choices:
                        total = m*values[-1]
                        for j,row in enumerate((s.RULES[a],s.RULES[d])):
                            for term in row:
                                total += values[2*s.lesson.TERMS.index(tuple(term))+j]
                        exhaustive.append([total,[s.NAMES[m],s.RULES[a],s.RULES[d]]])
            exhaustive.sort(key=lambda pair:(-pair[0],pair[1]))
            self.assertEqual(exhaustive[:8],ranked)
            self.assertEqual(ties,tuple(int(exhaustive[i][0]==exhaustive[i+1][0]) for i in (0,7)))
        with self.assertRaisesRegex(ValueError,'weights'):
            s.select(blocks,[0]*224+[10**12+1])

    def test_work(self):
        for size,pairs,comp,added in [(3,6,8,11),(9,16,24,18)]:
            box = [(0,np.array([11,16]),np.arange(size))]
            pool,_,weights = s.select(box,[0]*225)
            ops = s.meter(box,weights,0)
            self.assertEqual((min(8,pairs),pairs,comp,added),
                             (len(pool),ops['pair_scores'],ops['comparisons'],ops['insertions']))

    def test_orientation_and_blind(self):
        x = s.grade.fixed()[:16]
        labels = [1,1]+[0,1]*7
        _,qs,observed = s.decode(x,labels)
        self.assertEqual(s.decode(x,[1-y for y in labels]),(None,qs,observed))
        theta = s.lesson.initialize()
        swapped = [1-v for v in observed]
        for policy in ('live','blind'):
            u,v = [s.infer(theta,policy,qs,bits) for bits in (observed,swapped)]
            self.assertEqual(u==v,policy=='blind')
        with self.assertRaisesRegex(ValueError,'route labels'):
            s.decode(x,[1,0]+[0,1]*7)


if __name__=='__main__':
    unittest.main()
