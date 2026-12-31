"""Checks for cache accounting and selection effects."""
from collections import Counter
import unittest
if __package__:
    from . import check_star as s,check_requests as req
else:
    import check_star as s,check_requests as req


class Ledger(unittest.TestCase):
    def test_last_call(self):
        calls={}
        for n in (4,8):
            stats=Counter(family_scale_profiles=13000,coordinate_steps=16,accepted_moves=n,
                          starts=1,start_duplicates=4,unique_projections=1025,judged_repeats=16,
                          judged=1041,generated=1045,unselected_coordinate_trials=1040-n,
                          analysis_predictions=1041*n,incumbent_retests=16,commission_cells=12)
            s.validate_counts(stats,n)
            calls[n]=({},dict(mode=b'Bridge',grid=b'123',rows=b'x'*n),stats)
        records,true,original=req.ledger(calls,'grid')
        self.assertEqual([records[k]['stored'] for k in ('4','8')],[13,17])
        self.assertEqual(true['restored_grids'],1)
        self.assertEqual(true['restored_rows'],4)
        self.assertEqual(true['family_scale_profiles'],13000)
        self.assertEqual(true['judged'],2082)
        self.assertEqual(true['unselected_coordinate_trials'],2068)
        self.assertEqual(original['coordinate_steps'],32)
        self.assertEqual(original['judged'],1041)
        self.assertEqual(original['unselected_coordinate_trials'],1028)
        with self.assertRaises(ValueError):
            s.validate_counts(original,8)

    def test_commission_and_cache(self):
        x=[[],[0],[0,16]*5,[0,48]*5]
        for k,terms in [('Follow',[0,1,37,2]),('Bridge',[0,1,10,37])]:
            F=s.forms(x,k)
            self.assertEqual((1024*F[:,0,0]).tolist(),terms)
            y=s.orient([-39-u for u in terms])
            G=s.opening(y,F)
            self.assertEqual(G.shape[0],4)
            self.assertGreater(G.shape[1],0)
            self.assertTrue((G[1]>=30).all() and (G[1]<=50).all())
            self.assertLessEqual(G[3].max()-G[3].min(),36)


if __name__=='__main__':
    unittest.main()
