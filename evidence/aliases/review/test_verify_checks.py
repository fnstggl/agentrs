"""Goal and head boundary tests."""
import unittest

if __package__:
    from . import verify_checks as v
else:
    import verify_checks as v


class PreflightTests(unittest.TestCase):
    def test_head(self):
        self.assertEqual(v.best_errors([0,0,1,1],[0,1,0,1]),2)
        self.assertEqual(v.best_errors([1,1,1],[1,0,0]),1)
        self.assertEqual(v.best_errors([0,0,1,1],[0]*4),0)
        self.assertEqual(v.r.reversal([0,0,1,1],[0]*4),0)

    def test_joint(self):
        records,a=v.challenges()
        self.assertEqual(records['single_one_counts_per_512'],[[256,256],[256,256]])
        self.assertEqual(a['reward'],[.5,.49,.8628125])
        self.assertEqual(a['whole'],dict(settings=22,edits=3,tokens=9,resets=4,readings=4))

    def test_depth_and_direction(self):
        sample=v.goals(491)
        self.assertEqual(len(sample),128)
        direction=[]
        for w in sample[42:]:
            d,s,_=w[-3]
            target=w[-2][0]
            self.assertEqual({d,s},{target,w[-1][0]})
            direction.append(int(d==target))
        self.assertEqual(sum(direction),43)
        self.assertEqual(sum(len(v.r.encode(w)) for w in sample),v.workload(sample)['tokens'])


if __name__=='__main__':
    unittest.main()
