"""Falsification tests for the independent practice and optimizer checks."""
from copy import deepcopy
import unittest
from unittest.mock import patch
import numpy as np
import torch

if __package__:
    from . import training_review as t
else:
    import training_review as t

p = t.p


class Practice(unittest.TestCase):
    def test_causal_separation(self):
        examples = 0
        changed = 0
        for i in range(48):
            ep,_ = p.practice(0,i)
            a,b,c = p.credit(ep)
            if a is None:
                continue
            bad = deepcopy(ep)
            for w,v in bad[2]:
                v[-1] = (v[-1]+1)%4
            x,y,z = p.credit(bad)
            self.assertTrue(np.array_equal(a,x))
            self.assertEqual(c,z)
            examples += 1
            changed += int(not np.array_equal(b,y))
        self.assertGreater(examples,30)
        self.assertGreater(changed,30)

    def test_cache(self):
        raw = p.cached(0,p.BLOCKS[0],p.source())
        with patch.object(p,'cached',return_value=raw):
            for name in ('sizes','features','labels','counts'):
                flat = raw[name].ravel()
                value = flat[0]
                flat[0] += 1
                with self.assertRaisesRegex(ValueError,'practice mismatch'):
                    p.compare(0,p.BLOCKS[0])
                flat[0] = value
        raw['hash'] = np.asarray('wrong')
        with self.assertRaisesRegex(ValueError,'episode data'):
            p.check_inputs(0,p.BLOCKS[0],raw)

    def test_shuffle(self):
        data = p.cached(0,p.BLOCKS[0],p.source())
        for x,y,shuffled,g,n in t.batches(data):
            for idx in range(len(n)):
                self.assertTrue(torch.equal(y[g==idx].roll(1,0),shuffled[g==idx]))
                self.assertEqual(int((g==idx).sum()),int(n[idx]))

    def test_integrity(self):
        block = t.checkpoint(0,'delayed',1000)
        bad = deepcopy(block)
        bad['optimizer']['state'][0]['exp_avg'][0,0] += 1
        self.assertFalse(t.same(block,bad))
        x = deepcopy(block['metrics'])
        x['cpu'] += 1
        self.assertEqual(t.stable(x),t.stable(block['metrics']))
        x['model'] = 'bad'
        self.assertNotEqual(t.stable(x),t.stable(block['metrics']))

    def test_context_and_unobserved_flags(self):
        net = t.model(0)
        data = p.cached(0,p.BLOCKS[0],p.source())
        x,y,_,parents,n = next(t.batches(data))
        old = net.score(x.numpy(),parents.numpy())
        bad = x.clone()
        bad[parents==0] += 3
        new = net.score(bad.numpy(),parents.numpy())
        self.assertTrue(np.array_equal(old[parents!=0],new[parents!=0]))
        with torch.no_grad():
            net.encode[0].weight[:,3] += 10
            net.encode[0].weight[:,31] -= 10
        altered = net.score(x.numpy(),parents.numpy())
        self.assertTrue(np.array_equal(old,altered))
        # An artificial out-of-support coordinate can change the score.
        # This says nothing about the direction of deployment accuracy.
        bad = x.clone()
        bad[:,3] = 1
        self.assertFalse(np.array_equal(old,net.score(bad.numpy(),parents.numpy())))


if __name__=='__main__':
    unittest.main()
