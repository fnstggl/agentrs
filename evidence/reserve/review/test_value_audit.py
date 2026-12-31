"""Counterfactual practice invariants and corruption checks."""
import copy
import unittest
import numpy as np

if __package__:
    from . import value_audit as a
else:
    import value_audit as a


class ValueEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=a.paths.load(a.CACHE/'frozen')[0,'real',12][0]
        cls.sample=a.paid.read(a.ROOT/'value-practice-0.json.gz')['data'][0]

    def test_commitments(self):
        for field,message in [('part','split'),('receipt','actions'),('paid','paired'),
                              ('forecast','prediction'),('features','design'),('shared','cost'),
                              ('separate','cost'),('stop','terminal'),('benefit','terminal')]:
            record=copy.deepcopy(self.sample)
            if field=='stop':
                record[field]+=.02
            elif field=='benefit':
                record[field][2][1]-=.02
            elif field in ('shared','separate'):
                record[field]['actions']-=16
            else:
                record[field]='corrupt'
            with self.assertRaisesRegex(ValueError,message):
                a.verify(0,0,record,self.model)

    def test_physical_sign(self):
        (x,y),_,_,_=a.setup(1,500)
        z=[[1-q for q in w] for w in y]
        def forecast(replies):
            return a.forecast(a.combine(a.tally(x,replies,replies[0][0])),self.model)
        p=forecast(y)
        np.testing.assert_array_equal(p,forecast(z))
        menu,f=a.options(x,y,p)
        other,ff=a.options(x,z,p)
        self.assertEqual(menu,other)
        np.testing.assert_array_equal(f,ff)
        self.assertEqual(menu[:4],a.question_bank(len(x))[0])
        np.testing.assert_allclose(p,p.T,atol=1e-14)

    def test_n15(self):
        for i in range(564):
            (x,y),w,t,replay=a.setup(0,i)
            if len(x)==15:
                sequence,_=a.paid.schedule(9400000+i)
                self.assertEqual(w,sequence[15])
                self.assertEqual(t,sequence[16:])
                self.assertNotEqual(w,t[0])
                break
        else:
            self.fail('missing capped fixture')

    def test_shared_snapshot(self):
        table,features,p,(stop,returns)=a.simulate(2,88,self.model)
        x,y,menu,answers,follow,common,tests,replies=table
        for j in (0,4,6):
            new=x+[menu[j],follow]
            response=y+[answers[j],common]
            q=a.forecast(a.combine(a.tally(new,response,y[0][0])),self.model)
            loss=np.mean([(q[w[0]-1,w[2]-1]-(1^r[3]^y[0][0]))**2
                          for w,r in zip(tests,replies,strict=True)])
            self.assertAlmostEqual(stop-loss,returns[j,1],places=12)


if __name__=='__main__':
    unittest.main()
