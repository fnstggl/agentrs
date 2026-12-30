import unittest
from lab.stream_bound import canonical, support, consistent, answers
from lab.worlds.stream_edit import device,commissioning


class Bound(unittest.TestCase):
    def test_canonical(self):
        # Merge equivalent copies, discard unreachable states, preserve outputs.
        x=canonical([[1]*4,[0]*4],[2,0])
        self.assertEqual(x,canonical([[1,2,1,2],[0]*4,[0]*4,[1]*4],[2,0,0,3]))
        self.assertNotEqual(x,canonical([[1]*4,[0]*4],[0,2]))
        self.assertNotEqual(x,canonical([[1]*4,[0,0,0,1]],[2,0]))

    def test_all_families_answered(self):
        for seed in range(64):
            words=commissioning(seed)
            for kind in ('keep','relabel','escape','nest'):
                src,host=device(seed,kind)
                truth=canonical(host['graph'],host['labels'])
                # Repeat evidence to check that extra copies cannot manufacture
                # a distinction. There are no additional input interventions.
                data=[(w,list(answers(host['graph'],host['labels'],w))) for w in words]
                a,b,c=[s for _,s in consistent(src,data*4)]
                self.assertEqual(a,b)
                self.assertEqual(b,c)
                self.assertIn(truth,a)
                if kind=='relabel':
                    self.assertEqual(len(a),1)
                else:
                    self.assertIn(len(a),(29,53))
            self.assertIn(len(support(src,words)),(31,55))

    def test_counterexample(self):
        src,host=device(45,'escape')
        data=[(w,list(answers(host['graph'],host['labels'],w))) for w in commissioning(45)]
        rows=data*4
        rows[-1]=(rows[0][0],[*rows[0][1][:-1],(rows[0][1][-1]+1)%4])
        a,b,c=[s for _,s in consistent(src,rows)]
        self.assertEqual(a,b)
        self.assertTrue(a)
        self.assertFalse(c)


if __name__=='__main__':
    unittest.main()
