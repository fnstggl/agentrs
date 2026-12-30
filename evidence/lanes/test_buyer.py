import unittest
from random import Random
import numpy as np
from . import host,local,buyer,design,inverse,equivalence


class Test(unittest.TestCase):
    def test_placement(self):
        rng=Random(897)
        universe=local.library()
        self.assertEqual(len(universe),11760)
        self.assertEqual(len({buyer.sha(g) for g in universe}),11760)
        trials=host.stream(66711,'queries',40,2,True)
        left,right=np.array(trials).transpose(1,0,2)
        answers=local.finish(left,right,local.tables())
        for j in rng.sample(range(11760),50):
            rule=[universe[j]]
            expected=[host.answer(rule,0,q) for q in trials]
            np.testing.assert_equal(local.predict(rule,trials),expected)
            np.testing.assert_equal(answers[j],expected)
            np.testing.assert_equal(inverse.predict([rule],trials)[0],expected)

    def test_policy(self):
        h=54146
        start,menu,repeated,later=host.public(h)
        for law,f in host.draw(h).values():
            read=lambda a,b:host.answer(law,f,[a,b])
            paid,s,g,w=buyer.buy('active',start,menu,repeated,read)
            self.assertEqual(len(paid),16)
            norm,head=buyer.normalize(paid)
            self.assertEqual(head,f)
            for i,p in enumerate(s['log'],8):
                self.assertEqual(p['prefix'],buyer.sha(paid[:i]))
                self.assertEqual(p['query'],paid[i][:2])
                self.assertEqual(p['seal'],buyer.sha({k:p[k] for k in ('prefix','query','decision')}))
                decision=p['decision']
                self.assertEqual(decision['pick'],int(np.argmax(decision['gains'])))
            if not f:
                self.assertTrue(s['initial']['complete'])
                self.assertTrue(any(equivalence.equivalent(law,z) for z in g))
                self.assertTrue(all(buyer.fits(z,norm) for z in g))

    def test_joint(self):
        h=54146
        start,menu,repeated,later=host.public(h)
        g0,g1=map(lambda k:host.draw(h)[k][0],['direct','memory'])
        q,v=buyer.intervention([menu[0][0]],[g0,g1,g1],[2,1,3])
        self.assertEqual(v['classes'],2)
        self.assertEqual(max(v['gains']),16)
        self.assertNotEqual(host.answer(g0,0,q),host.answer(g1,0,q))
        plan=design.paired(start,menu[-1][0])
        self.assertEqual(plan[0],[[0]*8,start[1][1]])


if __name__=='__main__':
    unittest.main()
