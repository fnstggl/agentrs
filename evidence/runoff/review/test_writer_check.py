"""Adversarial fixtures for the writer audit without training or meters."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np
from runoff.review.check_flows import assemble,trace
from runoff.review.practice_check import plan
if __package__:
    from . import writer_infer as net, writer_check as audit
else:
    import writer_infer as net, writer_check as audit


class WriterAudit(unittest.TestCase):
    def test_design(self):
        words=plan()
        block,_=audit.panels(words)
        for k in (0,1):
            cols=np.array([25*(64*k+j)+i for i,j in ((4,5),(12,15),(24,20),(8,30))])
            model=audit.decode(cols.tolist())
            self.assertEqual(block[cols].sum(axis=0).tolist(),[trace(model,w)[-1] for w in words])
            edits=audit.rewrites(model)
            self.assertEqual(model,edits['restored'])
            self.assertNotEqual(assemble(model),assemble(edits['sham']))
            self.assertEqual([trace(model,w) for w in words],[trace(edits['sham'],w) for w in words])
            self.assertNotEqual(model[2],edits['cut'][2])
            mixed=cols.tolist()
            mixed[-1]=(mixed[-1]+1600)%3200
            with self.assertRaises(ValueError):
                audit.decode(mixed)

    def test_masks(self):
        words,y=plan(),list(range(32))
        u,z=audit.prefix(words,y,'repeat')
        self.assertEqual(z[:16],list(range(16)))
        self.assertEqual(z[16:22],list(range(10,16)))
        a,_=net.inputs(u,z)
        self.assertEqual(a[...,5].sum().item(),22)
        _,short=audit.prefix(words,y,'solo')
        self.assertEqual(short,y[:10])
        _,short=audit.prefix(words,y,'drop8')
        self.assertEqual(short,y[:24])

    def test_ties_and_rejection(self):
        cap=np.full((8,8,2,25),.04)
        out=net.expand(np.zeros((8,8)),cap,0.)
        self.assertEqual(len(out['codes']),32)
        self.assertEqual(audit.decode(out['codes'][0])[2],[[0,1],[2,3],[4,5],[6,7]])
        self.assertEqual([audit.decode(c)[0] for c in out['codes'][:2]],['Direct','Transit'])
        out['prefix']=audit.f.sha([plan(),list(range(32))])
        broken=deepcopy(out)
        broken['codes'][1]=broken['codes'][0]
        with self.assertRaises(ValueError):
            audit.candidates('normal',{},None,plan(),list(range(32)),broken,Counter())
        with self.assertRaises(ValueError):
            audit.candidates('normal',{},None,plan(),list(range(32)),out,Counter())


if __name__=='__main__':
    unittest.main()
