"""Challenge prefix checks on the released acquisitions."""
from copy import deepcopy
from pathlib import Path
import unittest
if __package__:
    from . import check_policy as p
    from . import check_profiles as u
else:
    import check_policy as p
    import check_profiles as u


class TestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row=p.v.archive(Path('allot'),'tapes','challenge')[3]
        cls.data=cls.row['data']

    def test_duplicate_boundary(self):
        x=p.v.schedule('blocks')
        z=p.columns(x,True)
        self.assertEqual([i+1 for i,(c,parts) in enumerate(z) if len(set((a,b) for a,b,m in parts))<len(parts)],[9])
        for k in p.v.LAWS:
            rule=p.v.site(197102,k)['v']
            self.assertEqual(p.decode(k,rule,z),p.v.count(k,rule,x))

    def test_rejection(self):
        z=deepcopy(self.data['events'][4]['before'])
        z['resampled']-=1
        with self.assertRaisesRegex(ValueError,'resample'):
            p.particles(z,4,True)
        t=deepcopy(self.row)
        t['data']['events'][5]['before']['design_predictions']+=1
        with self.assertRaisesRegex(ValueError,'entropy work'):
            p.buying(t,p.static(self.data['x']),self.data['y'])

    def test_count_bank(self):
        words=self.data['x']+[[[],[0]],[[255],[]],[[],[]],[[1,7],[3,8,9]]]
        for i,k in enumerate(('Queue','Flexible')):
            w=u.draws(411067+i)[:20]
            self.assertEqual(u.bitset(words,k,w).tolist(),[p.v.direct(k,a,words) for a in w.tolist()])

    def test_calibration(self):
        scores=u.score([-7.,-9.,-11.],[[0,1,2],[0,2,2]])
        self.assertLess(scores[0],scores[1])
        self.assertEqual(scores.tolist(),u.score([7.,9.,11.],[[0,1,2],[0,2,2]]).tolist())


if __name__=='__main__':
    unittest.main()
