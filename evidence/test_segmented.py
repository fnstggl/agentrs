from collections import Counter
from unittest import TestCase
from lab.segmented import Segment,solve,basis
from lab.stream_session import predict

class Boundary(TestCase):
    def test_variable_length(self):
        # Two traces require the same symbol to have different effects
        # after an arbitrary early boundary. Both start in state zero.
        init=[([0,1,2],[0,1,0,0])]*8
        rows=init+[([3,1,0],[0,0,0,1]),([3,2,0],[0,0,0,0])]
        b=basis(init,True)
        model=Segment(b,2,1,'share',rows,Counter())
        self.assertEqual(model.next((3,),1),())
        self.assertEqual(model.next((3,),2),(3,2))
        for w,z in rows:
            self.assertEqual(predict(model.compile(),w),z)

    def test_contradictory(self):
        data=[([0,1,2],[0,1,0,0])]*8
        self.assertFalse(solve(basis(data,True),data+[([0],[0,0])],Counter()))
