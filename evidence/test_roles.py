import unittest
from lab.roles import Updated,learn,abstract,BASE
from lab.reg_final import history

class Roles(unittest.TestCase):
    def test_permutations(self):
        g=((1,2,0,0)*4,(3,2,0,1)*4)
        r=tuple(tuple(reversed(a)) for a in reversed(g))
        self.assertEqual(abstract(g),abstract(r))
        self.assertEqual(learn([g,r,BASE]),(abstract(g),))
        self.assertEqual(learn([g]),())
    def test_invalid(self):
        block=[[[1,0],[1,0]]]
        u=Updated((BASE,()),[block],history(0),75)
        self.assertRaises(RuntimeError,u.export)
        u.refresh(1)
        u.listen(block)
        self.assertRaises(RuntimeError,u.export)
        u.refresh(1)
        p=u.export()
        u.refresh(1)
        self.assertEqual(len(u.log),2)
        self.assertEqual(u.export(),p)
        block[0][1][0]=0
        self.assertRaises(RuntimeError,u.export)
