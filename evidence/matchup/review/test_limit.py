import math
import unittest
from pathlib import Path
import numpy as np

if __package__:
    from . import limit
else:
    import limit


def scalar(g,x):
    total = 0
    prev = 0
    for now in x:
        total += int(now).bit_count()
        for i,j,d,s in g:
            if ((prev if d else now)>>i)&(now>>j)&1:
                total += s
        prev = now
    return total


class LimitChecks(unittest.TestCase):
    def test_predictions(self):
        random = np.random.default_rng(7182)
        x = random.integers(256,size=(320,2,10)).tolist()
        x.extend([[[0]*10,[255]*10],[[255]*10,[0]*10],[[0]*10]*2])
        g = [[i,i+1,i%2,1 if i%3 else -1] for i in range(6)]
        bank = [g,[[j,i,d,-s] for i,j,d,s in g],g]
        features = limit.design(x)
        expected = np.array([[scalar(p,a)>=scalar(p,b) for a,b in x] for p in bank])
        for p,y in zip(bank,expected):
            np.testing.assert_array_equal(limit.forecast(p,features),y)
        np.testing.assert_array_equal(limit.tally(limit.encode(bank),features),expected.sum(0))

    def test_support(self):
        # Six isolations force each interaction. No sampled hidden program is needed.
        with limit.posterior(Path('matchup')) as draw:
            for mixed in (False,True):
                rows = [[[0]*5,[0]*5,1]]
                graph = []
                for i in range(6):
                    a,b = 1<<i,1<<(i+1)
                    d = int(mixed and i<3)
                    j = [a,b,0,0,0] if d else [a+b,0,0,0,0]
                    k = [a,0,b,0,0]
                    s = 1 if i%2 else -1
                    rows.append([k,j,0] if s>0 else [j,k,0])
                    graph.append([i,i+1,d,s])
                out,_ = limit.case(rows,{'forced':graph},draw,64,128)
                self.assertEqual((out['D'],out['H']),(int(not mixed),int(mixed)))
                self.assertEqual((out['bayes'],out['discord'],out['errors']['forced']),(0.,0.,0.))
                with self.assertRaisesRegex(ValueError,'inconsistent posterior'):
                    limit.tally(limit.encode([graph]),limit.design([rows[1][:2]]),[1])

    def test_bias_and_scale(self):
        n = 32
        for p in np.linspace(0,1,41):
            expected = sum(min(i,n-i)/n*math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(n+1))
            gap = min(p,1-p)-expected
            self.assertTrue(-1e-12<=gap<=.5/math.sqrt(n))
        self.assertAlmostEqual(limit.radius(1.,16),limit.radius(1.)/4)


if __name__=='__main__':
    unittest.main()
