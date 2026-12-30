"""A legal reuse case, a single wrong count, and output inversion."""
from fractions import Fraction
import unittest
from aggregate.review.indicator_check import body
from lab.graph import Program
if __package__:
    from .service_audit import check_reuse
else:
    from service_audit import check_reuse


class TestServiceAudit(unittest.TestCase):
    def test_old_head(self):
        vm = Program.load(body([("plain",0,1,2),("plain",1,2,3)]))
        state = vm,[1.5,6.5],[Fraction(3,2),Fraction(13,2)]
        block = [((0,0,0,1),2),((9,1,3,2),7)]
        self.assertEqual(check_reuse(state,block,0),0)
        self.assertEqual(check_reuse(state,block+[((0,0,0,1),1)],0),1)
        mirrored = [(q,8-y) for q,y in block]
        self.assertEqual(check_reuse(state,mirrored,1),0)
        self.assertEqual(check_reuse(state,mirrored,0),2)


if __name__=="__main__":
    unittest.main()
