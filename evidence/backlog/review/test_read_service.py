"""Small synthetic adversarial examples for service accounting."""
import copy
from collections import Counter
import unittest

import numpy as np

if __package__:
    from . import read_service as audit
else:
    import read_service as audit


class ServiceChecks(unittest.TestCase):
    def test_paid_statistics(self):
        gen = np.random.default_rng(792405)
        x, y = gen.integers(28, size=(9, 12)), gen.choice([-1, 1], size=(9,12))
        spec, retained = audit.incremental(x, y, Counter())
        self.assertEqual(len(retained), 3025)
        self.assertEqual(retained[-1], 9)
        data = np.frombuffer(retained[:-1], dtype='<i8')
        for i, writes in enumerate((audit.m.HOLD, audit.m.UNDO)):
            rows = []
            for k in range(1,14):
                basis = [int(j==k) for j in range(14)]
                z = audit.m.trajectory([-1,basis,writes,[2,1,1]], x, y)
                rows.append(z.ravel())
            mat = np.asarray(rows, dtype=np.int64)
            np.testing.assert_array_equal((mat @ mat.T).ravel(), data[169*i:169*(i+1)])
            np.testing.assert_array_equal(mat @ y.ravel(), data[338+13*i:338+13*(i+1)])
        brief = audit.rp.program(spec)
        trial = audit.execute(brief['raw'], x, y)
        np.testing.assert_array_equal(trial, audit.m.trajectory(spec, x, y))

    def test_program_and_causality(self):
        spec = [-1,[0,2]+[-1]*12, audit.m.UNDO,[2,1,1]]
        brief = audit.rp.program(spec)
        a = np.tile([3,2,0,1], (4,3))
        b = np.ones_like(a)
        c = b.copy()
        c[:,2:] = -1
        early = audit.execute(brief['raw'], a, b)
        late = audit.execute(brief['raw'], a, c)
        np.testing.assert_array_equal(early[:,:3], late[:,:3])
        self.assertFalse(np.array_equal(early[:,3:], late[:,3:]))
        brief['sha'] = 'changed'
        with self.assertRaises(ValueError):
            audit.decode({},spec,brief,(),{},Counter())

    def test_cost_and_corruption(self):
        t = dict(x=[[1]*12], y=[[-1,1]*6], ok=True)
        spec = [0,[],[],[]]
        prior = dict(cpu=4.9, wall=4.91, kib=1000)
        cost = dict(cpu=.2, wall=.25, kib=990)
        actual = np.ones((1,12), dtype=np.int32)*5
        blob = audit.m.pack([t['x'], t['y']])
        info = dict(audit.rp.program(spec), prefix=audit.m.sig(blob), head=1,
                    memory=audit.m.sig(b''), transcript=len(blob), retained=0)
        info.update(serialized=len(audit.m.pack(info)), cost=cost,
                    cumulative=audit.m.total(prior,cost), ok=False)
        def invoke(receipt):
            return audit.check_step(t,1,receipt,spec,audit.m.sig(b''),0,[prior],(actual,None),Counter())
        self.assertEqual(invoke(info),(1,False))
        for name in ['ok', 'head', 'prefix', 'transcript', 'retained', 'memory', 'serialized', 'cumulative']:
            altered = copy.deepcopy(info)
            altered[name] = 'wrong'
            with self.assertRaises(ValueError):
                invoke(altered)

    def test_memory_scope(self):
        prior = np.zeros((4,3,46,48), dtype='<f8')[0,0]
        self.assertEqual(len(prior.tobytes()), 17664)
        self.assertEqual(prior.base.nbytes, 211968)


if __name__ == '__main__':
    unittest.main()
