"""Adverse return-table cases and numerical limits."""
from unittest import TestCase,main
if __package__:
    from . import check_operator as c
else:
    import check_operator as c
from splice import inverse,cold,access


class Operator(TestCase):
    def test_marginal_trap(self):
        rows=[[[0,0],0]]
        legal,counts=c.oracle(2,2,True,rows,[[0]])
        self.assertEqual(len(legal),12)
        self.assertEqual(counts,[[8,4]])
        out=inverse.solve(2,2,rows,[[0]])
        out["witness"]=[1,0,1,0]
        with self.assertRaisesRegex(ValueError,"not feasible"):
            c.verify(out,2,2,True,rows,[[0]],legal,counts,c.Counter())
        out["witness"]=list(legal[0])
        out["forecasts"]=[[7,5]]
        with self.assertRaisesRegex(ValueError,"histogram"):
            c.verify(out,2,2,True,rows,[[0]],legal,counts,c.Counter())

    def test_status_and_partial_witness(self):
        for solver in (inverse.solve,cold.solve):
            rows=[[[1],1],[[1,0],0]]
            conflict=solver(2,2,rows+[[[0,0],1]],[[0]])
            self.assertTrue(conflict["complete"])
            self.assertEqual((conflict["count"],conflict["forecasts"],conflict["witness"]),(0,[[0,0]],None))
            partial=solver(2,2,rows,[[0,1,0]],limit=1)
            self.assertFalse(partial["complete"])
            self.assertIsNone(partial["count"])
            self.assertIsNone(partial["forecasts"])
            if solver==cold.solve:
                self.assertIn(tuple(partial["witness"]),c.oracle(2,2,True,rows,[])[0])

    def test_unreachable(self):
        self.assertEqual(c.behavior_count(3,3),(16043,9))
        with self.assertRaises(ValueError):
            access.equivalent_count([9],2,1,False)
        for solver in (inverse.solve,cold.solve):
            r=solver(2,2,[[[0],0],[[1],0]],[[1,0,0,1]])
            self.assertEqual(r["count"],4)
            self.assertEqual(r["forecasts"],[[4,0]])

    def test_large_exact_integers_and_order(self):
        k,m=16,16
        for fn in (inverse.solve,cold.solve):
            r=fn(k,m,[[[3],15]],[[0],[3],[3,1]])
            self.assertEqual(r["count"],16**255)
            self.assertEqual(r["forecasts"],[[16**254]*16,[0]*15+[16**255],[16**254]*16])
        for order in ([1,2,3,3],[0,1,2],[3,1,True,0]):
            with self.assertRaises(ValueError):
                inverse.solve(2,2,[],[],order=order)

    def test_bad_spelling_after_impossible_prefix(self):
        for fn in (inverse.solve,cold.solve):
            with self.assertRaises(ValueError):
                fn(2,2,[[[0],0],[[0],1],[[2],1]],[])


if __name__=="__main__":
    main()
