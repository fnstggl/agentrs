"""Intervention, information and chain challenges without any optimizer."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
import numpy as np
import torch

if __package__:
    from . import training_check as c
else:
    import training_check as c


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root=Path('runoff')
        cls.manifest=json.loads((root/'practice.json').read_bytes())
        cls.log=json.loads((root/'real.json').read_bytes())

    def test_donor(self):
        z=np.arange(3200,dtype='f').reshape(100,32)
        data,indices,source=c.permutations(11,z)
        np.testing.assert_array_equal(data['real'],z)
        np.testing.assert_array_equal(data['cross'][:,10:]//32,source)
        np.testing.assert_array_equal(data['shuffled'][:,10:]%32,indices+10)
        for j in range(22):
            i=0
            visited=set()
            for _ in range(100):
                visited.add(i)
                i=source[i,j]
            self.assertEqual((i,len(visited)),(0,100))

    def test_feedback_mask(self):
        x=c.pc.plan()
        z=np.arange(32,dtype='f')[None,:]+20
        ix=c.writer.endpoints(x)
        mask=np.ones((1,32),bool)
        mask[:,16:]=False
        self.assertLessEqual(c.compare_features(z,ix.numpy(),mask),1e-5)
        def visible(values):
            return c.writer.unpack(torch.from_numpy(values),ix,torch.from_numpy(mask))
        base,g=visible(z)
        y=z.copy()
        y[:,16:]=np.nan
        y[:,:2]=np.nan
        self.assertTrue(torch.equal(base,visible(y)[0]))
        minus,s=visible(-z)
        self.assertTrue(torch.equal(base,minus))
        self.assertTrue(torch.equal(g,-s))
        y[:,11]+=5.
        self.assertFalse(torch.equal(base,visible(y)[0]))
        mask[:,3]=False
        with self.assertRaises(ValueError):
            visible(z)

    def test_reorder(self):
        x=c.pc.plan()
        z=np.arange(32,dtype='f')[None,:]+20
        ix=c.writer.endpoints(x)
        mask=np.ones((1,32),bool)
        mask[:,16:]=False
        base,_=c.unpack(z,ix.numpy(),mask)
        order=[0,1]+list(range(9,1,-1))+list(range(31,9,-1))
        new=c.writer.endpoints([x[i] for i in order])
        features,_=c.unpack(z[:,order],new.numpy(),mask[:,order])
        np.testing.assert_array_equal(features,base)

    def test_manifest_and_chain(self):
        bad=dict(self.manifest['shards'][0],reply='0'*64)
        with self.assertRaises(ValueError):
            c.pc.shard(bad,0)
        untouched=self.log
        for field in ('from','input'):
            candidate=deepcopy(untouched)
            candidate['training'][52][field]='0'*64
            with self.assertRaises(ValueError):
                c.chain(candidate,'real',self.manifest['shards'],{},
                        untouched['initial']['weights'],untouched['parameters'])
        parity=deepcopy(untouched['training'][:2])
        parity[1]['curves'][2][1]+=1.
        with self.assertRaises(ValueError):
            c.validate_parity(parity,untouched)


if __name__=='__main__':
    unittest.main()
