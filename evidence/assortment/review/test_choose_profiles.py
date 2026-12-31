"""Small comparator examples for Joint decision checks."""
from pathlib import Path
import gzip
import json
import tempfile
import unittest

import numpy as np

if __package__:
    from . import choose_profiles as audit
else:
    import choose_profiles as audit


class Profile(unittest.TestCase):
    def test_loss(self):
        rng=np.random.default_rng(3185179)
        y=rng.multinomial(6,np.full(8,1/8),size=(9,15))
        slow=np.array([sum(np.abs(y[:,i]-y[:,j]).sum() for j in range(15))
                       for i in range(15)])
        np.testing.assert_array_equal(audit.posterior_loss(y),slow)

    def test_mean_and_medoid(self):
        y=np.array([[[6,0],[6,0],[6,0],[3,3],[0,6]]])
        mean=abs(y.sum(1,keepdims=True)-y*5).sum((0,2))
        med=audit.posterior_loss(y)
        hits=np.full(5,12)
        self.assertEqual(audit.minimize(hits,mean)[0],3)
        self.assertEqual(audit.minimize(hits,med)[0],0)
        hits[4]=13
        self.assertEqual(audit.minimize(hits,med)[0],4)

    def test_seal(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'synthetic.json.gz'
            raw=bytes(12288)
            row=dict(b='s',g=0,k='l',n=16,sha=audit.prior.key(raw),bank=raw.hex())
            path.write_bytes(gzip.compress(json.dumps([row]).encode()))
            self.assertEqual(len(audit.load(path)),1)
            row['bank']='01'+row['bank'][2:]
            path.write_bytes(gzip.compress(json.dumps([row]).encode()))
            with self.assertRaises(ValueError):
                audit.load(path)


if __name__=='__main__':
    unittest.main()
