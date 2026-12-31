"""Synthetic graph and feature diagnostics for the learned prefill reader."""
import json
import unittest

if __package__:
    from . import memory_check as review
else:
    import memory_check as review
f = review.f
calibration = review.calibration


class Memory(unittest.TestCase):
    def graph(self,model):
        code = f.compiled(f.wire(model))[0]
        return f.wire(code)

    def test_reversibility(self):
        examples = [[0,12,11,0,156,0,156,12,6,157],[6,10,0,156,0,156],[1]]
        for model,_ in f.source(105379).values():
            raw = self.graph(model)
            live = f.simulate(model,examples)
            patches = review.variants(raw,model,live,examples)
            self.assertEqual(patches[2][0],raw)
            self.assertEqual(patches[1][1],live)
            self.assertEqual(patches[0][0]==raw,model[0]=='flat')
            self.assertEqual(patches[0][1],f.simulate(['flat',model[1],[],[]],examples))
            self.assertEqual(patches[0][2],patches[1][2])
            self.assertEqual(patches[0][2]-patches[2][2],7*(model[0]!='flat'))

    def test_mutations(self):
        raw = self.graph(f.source(100081)['total'][0])
        cut = review.intervene(raw,0)
        with self.assertRaises(ValueError):
            review.restore(cut,1)
        obj = json.loads(cut)
        obj['nodes'][-1][1] = obj['nodes'][-2][1]
        with self.assertRaises(ValueError):
            review.restore(f.wire(obj),0)

    def test_mixed_pairs(self):
        x = f.START + [[0,7+i,6,154] for i in (0,1,2,2)] + [[0,9,0,155]]
        a = [1,1,0,1,2,2,2]
        z = [1,1,0,0,2,2,1]
        blank = [1,1,0,0,0,0,0]
        self.assertEqual(review.distinction(x,a,z,blank),[5,4,2])
        self.assertEqual(review.distinction(x,a,[6-v for v in a],blank),[5,5,0])
        self.assertEqual(review.distinction(x,a,blank,blank),[5,0,0])
        with self.assertRaises(ValueError):
            review.distinction(x,a,z,z)

    def test_inputs(self):
        # Two explicit writes of two from key zero must use one incidence bit.
        x = f.START+[[0,9,9,0,156]]
        y = [1,1,4]
        a = calibration.features(x,y)
        self.assertTrue(a.equal(calibration.features(x,[6-j for j in y])))
        self.assertEqual(a[0,0,2,4],1)
        self.assertEqual(a[0,0,2,9],1)
        self.assertEqual(a[0,0,2,13],1)
        self.assertEqual(a[0,1,2].abs().sum(),0)

    def test_empty_prior(self):
        z = {(i,j):0. for i in range(21) for j in range(21)}
        vals = calibration.rollup(z,9,set(),[(i,j) for i,j in z if i<j])
        self.assertEqual(vals[:2],[210,0])
        self.assertAlmostEqual(vals[2],21.)
        self.assertAlmostEqual(vals[3],2.1)


if __name__=='__main__':
    unittest.main()
