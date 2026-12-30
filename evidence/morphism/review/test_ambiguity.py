"""Check response encoding, probe scores and a break of the first certificate."""
from collections import Counter
from pathlib import Path
import json
import unittest

import numpy as np
if __package__:
    from . import ambiguity as a
else:
    import ambiguity as a


class Probes(unittest.TestCase):
    def test_delayed(self):
        g = [[(s+1)%8]*4 for s in range(8)]
        y,z = [0]*8,[0]*7+[1]
        probes = a.signatures([(g,y),(g,z)])
        self.assertTrue(np.array_equal(probes[0],probes[1]))
        self.assertEqual(a.r.split(g,y,g,z),[0]*7)

    def test_codes(self):
        _,model,_ = next(a.prefixes())
        g,y = model['graph'],model['labels']
        x = a.signatures([(g,y)])[0]
        for j,packed in enumerate(x):
            labels = a.r.observe(g,y,a.word(j))
            code = sum(v*4**i for i,v in enumerate(reversed(labels[1:])))
            self.assertEqual(code,packed)

    def test_greedy(self):
        for n in (5,15):
            x = np.asarray([[i%k for k in (1,2,3,4)] for i in range(n)])
            expected = [sum(c*c for c in Counter(col).values()) for col in x.T]
            self.assertEqual(a.collision(x).tolist(),expected)

    def test_real_bound(self):
        proof = json.loads(Path(__file__).with_name('ambiguity.json').read_text())['proofs'][0]
        uid = tuple(proof['unit'])
        base,paid = next((b,p) for k,b,p in a.prefixes() if k==uid)
        models,keep,_ = a.support(base,paid,a.r.script_bank(base))
        self.assertTrue(keep)
        x = a.signatures(models)
        cert = a.certify(models,x,proof['pairs'])
        for k,v in cert.items():
            self.assertEqual(proof[k],v)
        with self.assertRaisesRegex(ValueError,'weight bound'):
            a.certify(models,x,proof['pairs'][:1])


if __name__=='__main__':
    unittest.main()
