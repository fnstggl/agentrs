import unittest
from lab.growing_trial import *
from lab.growing import ALL


class Growing(unittest.TestCase):
    def test_bayes(self):
        prior=(.35,.5)
        chooser=np.random.default_rng(156)
        for kind in ('both','config','keep','invert'):
            f=job(156,2,kind)
            xs=chooser.choice(4096,16,replace=False)
            rows=[(x,f(int(x))) for x in xs]
            b=Belief()
            for x,y in rows:
                b.hear(x,y)
            self.assertTrue(all(np.array_equal(i,j) for i,j in zip(b.ok,Belief.batch(rows[::-1]).ok)))
            offers=chooser.choice(4096,8,replace=False)
            z,_,p=b.compute(prior,offers)
            for a,q in zip(offers,p):
                if 1e-10<q<1-1e-10:
                    z1=Belief.batch(rows+[(a,1)]).compute(prior)[0]
                    self.assertAlmostEqual(z*q,z1,14)
            self.assertTrue(np.allclose(b.compute(prior,xs)[2],[y for x,y in rows]))

    def test_blind(self):
        _,prior,_,plan0=practice(157)
        r=[acquire(157,0,k,prior,plan0,'blind') for k in ('command','config')]
        for a in r:
            self.assertEqual([x['test'] for x in a['trace']],plan0)
            self.assertEqual(a['read'][16]['arms']['live'],a['read'][16]['arms']['restart'])
        self.assertEqual(r[0]['trace'][0],r[1]['trace'][0])


class Extra(unittest.TestCase):
    def test_fit(self):
        from lab.layer_check import grade,truth
        prior=(.35,.5)
        r=acquire(159,2,'both',prior,None,'live')
        y=truth(159,2,'both')[0]
        for m in (16,32):
            a=r['read'][m]['arms']
            grade(a['expanded']['tree'],a['expanded'],r['rows'][:m],y)
            self.assertEqual(r['read'][16]['arms']['expanded']['tree'],a['expanded']['tree'])
        self.assertEqual(r['read'][16]['arms']['expanded'],r['read'][16]['arms']['expanded_cold'])


class ScoreCheck(unittest.TestCase):
    def test_separate_cuts(self):
        import json
        from lab.growing_read import assess
        prior=(.35,.5)
        data={m:acquire(159,2,'both',prior,None,m) for m in ('live','cut')}
        out=assess(json.loads(json.dumps(data)),dict(prior=prior))
        for m in ('16','32'):
            self.assertIn('buy_cut'+m,out)
            self.assertIn('cut'+m,out)
            self.assertIn('upper_expanded'+m,out)
