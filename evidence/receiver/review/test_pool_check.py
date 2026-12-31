"""Synthetic attacks on support indexing, Hamming scores and stable diversity."""
import unittest
import numpy as np

if __package__:
    from . import pool_check as p
else:
    import pool_check as p


class PoolTests(unittest.TestCase):
    def test_rank_stream(self):
        self.assertEqual(next(p.mt(5489)),14514284786278117030)
        blocks = [(0,np.array([1,7]),np.array([4,9,15])),(1,np.array([6]),np.array([22]))]
        wanted = [[m,int(i),int(j)] for m,aa,dd in blocks for i in aa for j in dd]
        rank = np.array([6,2,0,4,4])
        got = p.retrieve(blocks,rank)
        self.assertEqual(got.tolist(),[wanted[k] for k in rank])
        with self.assertRaisesRegex(ValueError,'outside'):
            p.retrieve(blocks,np.array([7]))

    def test_binary_distances(self):
        draws = np.array([[0,1000,565],[0,1000,565],[1,1000,565],[1,932,11],[0,15000,1799]])
        rng = p.mt(18896350)
        random = [next(rng)%32 for _ in range(256)]
        expected = []
        for m,a,d in draws:
            va,vd = p.sc.RULES[a],p.sc.RULES[d]
            rows = []
            for x in range(256):
                def bit(r):
                    u = p.sc.lesson.context(*p.sc.lesson.unpack(x)[:2])
                    return any((u[i],u[j])==(b,v) for i,b,j,v in r)
                first,hold = bit(va),bit(vd)
                fork = lambda j:p.sc.lesson.answers(va,vd,256+32*x+j)[m]
                rows.append([first,hold,not first and hold,first and (not m or hold),
                             not first and (not m or hold),m,fork(31-x%32),fork(random[x])])
            expected.append(rows)
        ref = np.asarray(expected).transpose(0,2,1)
        actual = np.unpackbits(p.responses(draws),axis=2,bitorder='little')
        np.testing.assert_array_equal(ref,actual)
        sums = (ref[None]!=ref[:,None]).sum(axis=(1,3))
        np.testing.assert_array_equal(sums,p.distances(draws))

    def test_normalization(self):
        draws = np.array([[0,5,11],[0,5,11],[1,6,33]])
        counts = p.distances(draws)
        w = {'live':[.125]*8,'inclusive':[.125]*8}
        revised = p.utilities(draws,counts,w,'live')
        original = p.utilities(draws,counts,w,'inclusive')
        np.testing.assert_allclose(revised,1.5*original)
        self.assertEqual(revised[0],revised[1])
        self.assertEqual(revised[2],2*revised[0])
        self.assertEqual(p.utilities(draws,counts,w,'common').tolist(),[-2,-2,-1])
        self.assertEqual(p.utilities(draws,counts,w,'random').tolist(),[0,1,2])

    def test_lex_and_repeats(self):
        rows = np.array([[0,1,4],[0,1,4],[0,1,5],[1,1,4],[1,2,5],
                         [0,2,3],[1,3,9],[1,3,1],[1,3,4],[0,5,0],[1,1,2]])
        values = np.zeros(len(rows))
        order,chosen,plain,unique,distinct = p.keep(rows,values)
        self.assertEqual(order.tolist(),list(range(len(rows))))
        self.assertEqual(plain,[0,2,3,4,5,6,7,8])
        self.assertEqual(chosen,[0,4,6,9,2,3,5,7])
        self.assertEqual((unique,distinct),(10,4))


if __name__=='__main__':
    unittest.main()
