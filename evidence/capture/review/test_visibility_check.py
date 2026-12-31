"""Challenge the reader against in-memory corruption of existing probes only."""
from copy import deepcopy
import json
import unittest

if __package__:
    from . import limits_check as finite
    from . import visibility_check as v
else:
    import limits_check as finite
    import visibility_check as v


class Integrity(unittest.TestCase):
    def test_witness(self):
        rows = json.loads((v.ROOT/'capture/limits.json').read_bytes())
        for index in (0,1,4,5):
            item = rows[index]
            kind = item['law']
            law = v.laws(item['g'])[kind]
            pair = item['masked']
            self.assertEqual(finite.verify(pair,law,kind,True),index<4)
            corrupt = deepcopy(pair)
            corrupt['replies'][2][1] += 1
            with self.assertRaises(ValueError):
                finite.verify(corrupt,law,kind,True)
            with self.assertRaises(ValueError):
                finite.verify(dict(pair,lots=3),law,kind,True)

    def test_zeros(self):
        g = 2
        x = v.inputs(g,0)
        for kind in ('guard','copy'):
            tree,s = v.laws(g)[kind]
            z,_,_ = v.observe(kind,tree,x)
            self.assertEqual(v.orientation(z[:2],s*z[:2]),(1,[0,0]))
            self.assertEqual(v.orientation(z,s*z)[0],-1)

    def test_mask_condition(self):
        x = v.inputs(0,2)
        t,s = v.laws(0)['copy']
        z,state,take = v.observe('copy',t,x)
        actual,_ = v.classify(x,s*z,state,take,True)
        missing,_ = v.classify(x,s*z,state,take & False,True)
        self.assertEqual(actual['delayed'],missing['delayed'])
        self.assertGreater(actual['masked'][0],0)
        self.assertEqual(missing['masked'],[0,[]])


if __name__=='__main__':
    unittest.main()
