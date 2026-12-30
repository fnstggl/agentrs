"""Synthetic checks. No compilation, production imports, or archive reads."""
from itertools import product
import unittest
if __package__:
    from . import inspection as a
else:
    import inspection as a


class TestStrip(unittest.TestCase):
    def test_current_and_previous(self):
        bank=[a.OLD, [*a.OLD[:2],1], [[0]*16,[11]*16,0], [[0]*16,[11]*16,1]]
        bands=[[4,5,6,192,5,5,7,5],[0,1,10,11,12,13,0,192],[192]*8]
        expect=[[6,0,0],[3,0,0],[0,7,0],[0,1,0]]
        self.assertEqual(a.predict(bank,bands).tolist(),expect)
        self.assertEqual([[a.reading(g,q) for q in bands] for g in bank],expect)
        self.assertEqual(a.calibrated([[[192]*32,64],[[5]*32,32]])[1:],(1,True))
        self.assertEqual(a.calibrated([[[192]*32,64],[[5]*32,63]])[1:],(1,False))
        corrupt=[[0,4]+[4]*14,[11]*16,0]
        with self.assertRaises(ValueError):
            a.mask(corrupt)

    def test_counting_independently(self):
        for m,k in product((0,1),repeat=2):
            total=0
            for word in product(range(4),repeat=5):
                likelihood=1
                for token in word:
                    likelihood*=(163,7,13,9)[token]
                def output(bit,mode):
                    bits=[bool(v&bit) for v in word]
                    return sum(cur and not (prev and mode) for cur,prev in zip(bits,[False]+bits))
                if output(1,m)==output(2,k):
                    total+=likelihood
            self.assertEqual(total,a.matching(7,13,9,m,k,5))

    def test_boundary_probability(self):
        self.assertEqual(a.material_weight(a.mask(a.OLD)),1)
        self.assertEqual(a.material_weight(a.mask([[0]*16,[0]*16,0])),4**15)

    def test_rank_tampering(self):
        g=[*a.OLD[:2],1]
        bank=[a.OLD,g]
        mass=[.25,.75]
        scores,den,u=a.rank(bank,mass)
        self.assertGreater(scores[1],scores[0])
        fake=dict(raw={"pooled":a.OLD},solver=dict(selected=0,agreement=scores[0]/den,
                                                  predictions=1,signatures=u))
        with self.assertRaisesRegex(ValueError,"suboptimal"):
            a.medoid(bank,mass,{},fake)
        fake["raw"]["pooled"]=g
        fake["solver"].update(selected=1,agreement=scores[1]/den)
        self.assertEqual(a.medoid(bank,mass,{},fake),(0.,1))

    def test_resealed_bad_forecast(self):
        h=7
        starts=a.stream(h,"start",7,16)
        prefix=[[192]*32]+[a.encode(q,[1]*16) for q in starts]
        ledger=[[q,64-a.reading(a.OLD,q)] for q in prefix]
        q=a.encode(starts[0],[2]*16,False)
        dec=a.choice("active",ledger,a.stream(h,"passive",1)[0],q,None)
        self.assertEqual((dec["pick"],dec["count"],dec["question"]),(0,482,q))
        dec["forecasts"]="f"*64
        log=dict(decision=dec,seal=a.sha(dec),prob=1.)
        with self.assertRaisesRegex(ValueError,"acquisition"):
            a.transcript({"session":{"log":[log]}},h,"code","active",a.OLD,1,None,a.Counter())


if __name__=="__main__":
    unittest.main()
