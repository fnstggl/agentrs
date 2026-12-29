import unittest
from motif_trial import *
from swm2.v3gpu.motif import paths,features,catalogue,evaluate,E


class TestMotifs(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(list(paths((1,4,(0,(1,3,2),1)))),[(0,3,2)])
        cat=catalogue(5,(5,))
        self.assertEqual(len(cat[1]),26880)
        m=Motifs(torch.arange(32).view(2,4,4).float())
        bank=(A.Bank(torch.randn(1,8),torch.tensor([True])),F.E.B.Piece(torch.randn(1,9),45))
        _,emit,bias=m.prepare(bank,5)
        scores=(4*m.weights()).log()
        for j in range(0,len(bias),457):
            s=sum(float(scores[u]) for u in paths(emit(j).tree))
            self.assertAlmostEqual(float(bias[j]),s,places=5)
        self.assertTrue(torch.equal(Motifs.empty().weights(),torch.full((2,4,4),.25)))

    def test_balance(self):
        a=torch.eye(4).repeat(2,1,1)
        b=a.flip(-1)
        self.assertFalse(torch.equal(Motifs(a).weights(),Motifs(b).weights()))
        self.assertTrue(torch.equal(Motifs(a,'independent').weights(),Motifs(b,'independent').weights()))
        tasks,targets,links=worlds(START,0)
        alt,_,_=worlds(START,0,True)
        for u,v in zip(tasks,alt):
            self.assertTrue(torch.equal(u[0],v[0]))
        self.assertTrue(torch.equal(targets[1][0],targets[2][0]))
        for perm in links:
            self.assertEqual(sorted(perm),list(range(4)))

    def test_four_instructions(self):
        gen=torch.Generator().manual_seed(42)
        bank=(A.Bank(torch.randn(1,8,generator=gen),torch.tensor([True])),
              F.E.B.Piece(torch.randn(1,9,generator=gen),45))
        x=torch.randn(9,5,generator=gen)
        cat=catalogue(5,(5,))
        _,emit,_=Motifs.empty().prepare(bank,5)
        ix=torch.arange(0,len(cat[0]),503)
        programs=[emit(int(j)) for j in ix]
        z=evaluate(bank,x,E.universal()[:2],cat,ix)
        got=F.render(programs,x,E.move(bank[1],E.universal()[:2]))
        torch.testing.assert_close(got,z.transpose(0,1).flatten(0,1))
        for a,b in zip(programs,z[0]):
            torch.testing.assert_close(F.C.evaluate(a,x),b,atol=2.e-6,rtol=2.e-5)
