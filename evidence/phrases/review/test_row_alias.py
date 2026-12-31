"""Independent semantic and counting checks of post hoc ambiguity diagnostics."""
import unittest
import numpy as np
if __package__:
    from . import row_alias as a, rival_support as r
else:
    import row_alias as a, rival_support as r


class Alias(unittest.TestCase):
    def test_other_rows(self):
        m,_,_,_ = a.base.fixture(438801)
        partitions, witnesses = a.base.aliases(m)
        self.assertEqual((partitions,witnesses), (1,4))
        d = a.completions(m)
        for i in a.W:
            self.assertEqual(d[i][frozenset(m[i])],witnesses)
            first = next(b for b in d[i] if b != m[i])
            q = dict(m)
            q[i] = first
            self.assertEqual(a.base.aliases(q)[1], d[i][first])

    def test_filter(self):
        m,_,_,_ = a.base.fixture(116)
        options = a.indexed(m)
        words = [[0,1,1,1,1,2,1], [3,2,1,4,3,2,1], [1,0,0,2,1,1,1]]
        candidates = options[1][0]
        table = np.repeat(a.board(m)[None,:,:],len(candidates),axis=0)
        for j,b in enumerate(candidates):
            table[j,1] = False
            table[j,1,list(b)] = True
        for mode in ('optimal','suffix'):
            predictions = a.fast(mode, table, words)
            for j,b in enumerate(candidates):
                alt = dict(m)
                alt[1] = b
                expected = [z for w in words for z in a.base.quote((mode,alt,1),w)]
                self.assertEqual(predictions[j].tolist(),expected)
            for truth in ('optimal','suffix'):
                y = [a.base.quote((truth,m,1),w) for w in words]
                observed = a.matching(m, options, mode, words, y, truth==mode)
                valid = [b for b,z in zip(candidates,predictions) if np.array_equal(z,np.ravel(y))]
                self.assertEqual(valid, [b for b,_ in observed[1]])

    def test_weight(self):
        x = [(1,10,2),(1,11,3),(1,12,1)]
        pred = {(1,10):np.array([1,2,4]),(1,11):np.array([3,2,1]),(1,12):np.array([3,1,4])}
        self.assertEqual(a.posterior(x,pred), (2+1+3, 6))

    def test_aliasing(self):
        w = [[1,1,1,1]]
        for mode in ('optimal','suffix'):
            z = [[4,1,3,2 if mode=='optimal' else 4]]
            equations = r.clauses(mode,w,z)
            bits = {}
            self.assertTrue(r.propagate(equations,bits))
            self.assertEqual(bits,{(1,1):1})
            impossible = r.clauses('suffix' if mode=='optimal' else 'optimal',w,z)
            self.assertTrue(impossible is None or not r.propagate(impossible,{}))
        self.assertFalse(r.propagate([],{(2,j):1 for j in range(1,14)}))

    def test_direct(self):
        m,_,_,_ = a.base.fixture(8901)
        for mode in ('optimal','suffix'):
            env = mode,m,-1
            w = [[0]*28]
            for i in a.W:
                w.append([[i,j] for j in a.W])
            flat = [w[0],a.base.policy_word(m)]+sum(w[1:],[])
            y = [a.base.quote(env,z) for z in flat]
            recovered, counts = r.solve(flat,y)
            self.assertEqual(recovered, env)
            self.assertEqual(counts[mode], 576)


if __name__ == '__main__':
    unittest.main()
