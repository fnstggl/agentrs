"""Independent checks with explicit measurements on small domains."""
import unittest
import numpy as np

if __package__:
    from .frontier import solve
    from .frontier_check import answer
else:
    from frontier import solve
    from frontier_check import answer


LEFT = [(0,6),(1,7),(2,7),(3,6),(4,6),(5,7),(0,7)]
RIGHT = [(1,7),(0,6),(4,6),(5,7),(2,7),(1,6),(4,7)]
H1 = ("history",LEFT,list(range(8)),0)
H2 = ("history",RIGHT,list(range(7,-1,-1)),0)
S = ("simple",[],[4],1)


def column(model,x,u,v):
    kind,pairs,leaves,flip = model
    if kind=="simple":
        bit = x[leaves[0]]
    else:
        h = {6:u,7:v}
        pieces = [None]*7+[x[j] for j in leaves]
        for i,(a,b) in reversed(list(enumerate(pairs))):
            pieces[i] = np.where(x[a]<h[b],pieces[2*i+1],pieces[2*i+2])
        bit = pieces[0]
    return 3-bit if flip else bit


class TestFrontier(unittest.TestCase):
    def test_correlated_row_mixture(self):
        bank = [H1,H2,S]
        mass = [2,3,4]
        x = np.indices((4,)*8,dtype=np.uint8).reshape(8,-1)
        direct = []
        for u in range(4):
            for v in range(4):
                cols = [column(row,x,u,v) for row in bank]
                votes = np.zeros((4,x.shape[1]),int)
                index = np.arange(x.shape[1])
                for j,c in enumerate(cols):
                    votes[c,index] += mass[j]
                correct = [int(votes[c,index].sum()) for c in cols]
                direct.append((u,v,correct,int(votes.max(axis=0).sum())))
        for height in (1,2,24):
            expected = [0]*3
            goal = 0
            for t in range(height):
                dist = [1]+[(4**t-1)//3]*3
                for u,v,full,maximum in direct:
                    p = dist[u]*dist[v]*4**(2*(height-t-1))
                    for j,n in enumerate(full):
                        expected[j] += p*n
                    goal += p*maximum
            denominator = sum(mass)*4**(8+2*(height-1))*height
            report = solve(bank,mass,height)
            d = report["exact"]
            self.assertEqual(max(expected)*d["denominator"],d["best"]*denominator)
            self.assertEqual(goal*d["denominator"],d["unrestricted"]*denominator)

    def test_separation(self):
        s = solve([H1,H2])
        self.assertEqual(s["gap"],0)
        first,test = s["witness"]["sheet"][:2]
        self.assertNotEqual(answer(*H1[:3],test,first),answer(*H2[:3],test,first))

    def test_alias_and_prior(self):
        a,b,c = [("simple",[],[i]) for i in range(3)]
        s = solve([a,b,c,a,a])
        self.assertEqual((s["distinct"],s["gap"],s["selected"]),(3,0,0))
        self.assertEqual(s["best"],solve([a,b,c],[3,1,1])["best"])
        self.assertEqual(solve([a,a])["best"],1.0)
        self.assertEqual(solve([a,b,c])["gap"],1/16)

    def test_budget(self):
        result = solve([H1,H2],cap=1)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["unrestricted"])
        with self.assertRaises(ValueError):
            solve([("history",[(0,0)]*7,list(range(8)))])
        with self.assertRaises(ValueError):
            solve([H1,H2],masses=[1,0])


if __name__=="__main__":
    unittest.main()
