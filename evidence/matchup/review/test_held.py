"""Independent arithmetic checks and adversarial mutations for the held reader."""
import unittest
import numpy as np
from pathlib import Path
from copy import deepcopy

if __package__:
    from . import verify_held as v
else:
    import verify_held as v


class ReaderTests(unittest.TestCase):
    def test_weighted_d01(self):
        q = v.Questions(93042)
        rng = np.random.default_rng(32198)
        for a in [np.zeros(84),rng.uniform(-1,1,84),rng.uniform(-10,10,84)]:
            g = v.integer(a)
            data = v.weighted_bytes(g)
            bits = v.pilot.run(data,q.words)
            np.testing.assert_array_equal(bits,v.arithmetic(g,q.design))
        g['bias'] = v.LIMIT
        with self.assertRaisesRegex(ValueError,'bound'):
            v.weighted_bytes(g)

    def test_geometry(self):
        expected = np.diag(v.GRAM)
        np.testing.assert_array_equal(expected[:28],[30/8]*28)
        np.testing.assert_array_equal(expected[28:],[27/8]*56)
        self.assertEqual(v.GRAM[0,1],10/8)
        self.assertEqual(v.GRAM[0,28],18/8)
        self.assertGreater(np.linalg.eigvalsh(v.GRAM).min(),0)

    def test_intervention(self):
        g = v.integer([1.,.25]+[0.]*82)
        t = dict(target=0,small=1,importance=[3.75,3.75/16])
        first,last,again = v.interventions(g,t,False)
        self.assertEqual(first['edges'][0],0)
        self.assertEqual(last['edges'][1],0)
        self.assertEqual(g,again)
        with self.assertRaisesRegex(ValueError,'edit targets'):
            v.interventions(g,dict(t,target=1),False)

    def test_bad_pair(self):
        x = dict(terms=[0,28],weights=[0,0],loss=0,gain=0,individual=[0,0],options=3402)
        with self.assertRaisesRegex(ValueError,'admissibility'):
            v.verify_step(x,[],np.zeros(84),True)
        x['terms'] = [5,6]
        with self.assertRaisesRegex(ValueError,'suboptimal step'):
            v.verify_step(x,[],np.eye(84)[0],True)


class EvidenceMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rivals = v.read(Path('matchup'),'rivals',0)
        cls.held = v.read(Path('matchup'),'held',0)
        cls.q = next(i for i,row in enumerate(cls.held)
                     if row['data']['16']['trace']['edit'] is not None)

    def mutate(self,fn,label):
        i = self.q
        rows = self.rivals[i]['paid'][:16]
        record = deepcopy(self.held[i]['data']['16'])
        v.checked_exports(record,rows,None)
        fn(record)
        with self.assertRaisesRegex(ValueError,label):
            v.checked_exports(record,rows,None)

    def test_six_term_weight(self):
        def adjust(record):
            record['trace']['steps']['rolling'][-1]['weights'][0] += 1
        self.mutate(adjust,'sparse export')

    def test_cut_reversal(self):
        def exchange(record):
            edit = record['trace']['edit']
            edit['target'],edit['small'] = edit['small'],edit['target']
        self.mutate(exchange,'edit targets')

    def test_blind_binding(self):
        def corrupt(record):
            record['trace']['blind']['inputs'][0] = '0'*64
        self.mutate(corrupt,'signed input')

    def test_offer_change(self):
        r = deepcopy(self.rivals[self.q])
        g,f = v.pilot.laws(r['group'])[r['kind']]
        r['paid'][12][2] ^= 1
        with self.assertRaisesRegex(ValueError,'transcript'):
            v.pilot.transcript(None,r,g,f,v.pilot.public(r['group']),'design',None)


if __name__=='__main__':
    unittest.main()
