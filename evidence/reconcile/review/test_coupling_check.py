"""Numerical, resource and rejection checks without development data."""
import unittest
import numpy as np
from lab import exchange,coupling
if __package__:
    from . import coupling_math as m
    from .coupling_deploy import direct,execute
else:
    import coupling_math as m
    from coupling_deploy import direct,execute


class Check(unittest.TestCase):
    def test_message_derivative(self):
        r = np.random.default_rng(462708)
        n = 36
        data = (r.normal(size=(2,n,14)),r.normal(size=(2,n)),np.ones((2,n)),
                r.normal(size=(2,6)),r.normal(size=(2,n,6)),r.integers(2,size=(2,6)))
        for mode in ('live','shuffled','single'):
            w = m.params(coupling.initialize(mode))
            loss,g = m.objective(w,data,mode)
            for name,index in [('encoder.weight',(7,3)),('step.weight',(4,19)),('score.bias',0)]:
                values = []
                old = w[name][index]
                for change in (-1e-5,1e-5):
                    w[name][index] = old+change
                    values.append(m.objective(w,data,mode)[0])
                w[name][index] = old
                self.assertAlmostEqual((values[1]-values[0])/2e-5,g[name][index],places=8)

    def test_conflict_and_joint_vote(self):
        x = np.random.default_rng(519186).integers(4,size=(300,4,9))
        for law in ('direct','range','peak'):
            t = 1 if law=='direct' else 3
            spec = law,list(range(9)),[] if t==1 else list(reversed(range(9)))
            picks = [[m.MOVES.index((2*i,2*i+1,t)),mass] for i,mass in enumerate((1,16,25,32))]
            vm = exchange.compile_edit(spec,picks)
            guess,continuous = direct(spec,picks,x)
            np.testing.assert_array_equal(execute(vm.dump(),x),guess)
            np.testing.assert_array_equal(exchange.continuous(spec,picks,x)>=0,continuous)
            with self.assertRaises(ValueError):
                exchange.compile_edit(spec,picks+[picks[0]])
            with self.assertRaises(ValueError):
                exchange.compile_edit(spec,[[0,0]])

    def test_coded_anchor_and_empty_labels(self):
        x = np.random.default_rng(142673).integers(4,size=(48,4,9))
        spec = 'range',list(range(9)),list(reversed(range(9)))
        a = m.evidence(spec,x,[(0,1),(1,0)])
        b = exchange.features(spec,x,[(0,0),(1,1)])
        for p,q in zip(a,b):
            np.testing.assert_allclose(p,q,atol=1e-11)


if __name__=='__main__':
    unittest.main()
