import unittest
import itertools
import numpy as np
if __package__:
    from . import quota as q
else:
    import quota as q


class Exact(unittest.TestCase):
    def test_three_swaps(self):
        table,values,_=q.dictionary()
        base=[table.index((i%8,(i+1)%8,(i+3)%8,0,0)) for i in range(24)]
        choices=[[x] for x in base]
        for k in range(3):
            choices[k]=[base[0],base[1],base[2],base[k]^1]
        fit,w=q.exact(choices,1000)
        full=[]
        for v in itertools.product(*choices):
            if all(sorted(table[i][j] for i in v)==[h//3 for h in range(24)] for j in range(3)):
                full.append(list(v))
        self.assertEqual(len(full),w['solutions'])
        self.assertIn(fit,full)
        def risk(v):
            return sum(int(np.count_nonzero(values[v]!=values[u])) for u in full)
        self.assertEqual(w['loss_sum'],min(map(risk,full)))
        self.assertEqual(risk(fit),w['loss_sum'])
        self.assertIsNone(q.exact(choices,2)[1]['solutions'])

    def test_single(self):
        x=[[[49,j] for j in (0,1,2,4,8,16,32,64)]]
        for bit in range(8):
            y=[[(v>>bit&1)^1 for _,v in x[0]]]
            self.assertEqual(q.solve(x,y)[0],[0,[bit]])


if __name__=='__main__':
    unittest.main()
