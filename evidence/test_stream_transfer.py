from itertools import product
import unittest
from lab.worlds.stream_transfer import device
from test_stream_edit import trace, minimal, shape


class Transfer(unittest.TestCase):
    def test_interface(self):
        forms=set()
        sizes=set()
        for k in range(128):
            src,hidden,setup=device(k)
            self.assertEqual((src,hidden,setup),device(k))
            self.assertEqual(len(src['graph']),3)
            self.assertEqual(len(set(src['labels'])),3)
            self.assertEqual(set(src['labels']),set(hidden['labels']))
            self.assertTrue(minimal(hidden))
            forms.add(shape(hidden))
            sizes.add(len(hidden['graph']))
            self.assertEqual(len(set(setup)),8)
            self.assertTrue(all(isinstance(w,tuple) and len(w)==6 for w in setup))
            edges=set()
            for w in setup:
                self.assertEqual(trace(src,w),trace(hidden,w))
                pos=0
                for a in w:
                    edges.add((pos,a))
                    pos=src['graph'][pos][a]
            self.assertEqual(len(edges),9)
            self.assertEqual(len({a for _,a in edges}),3)
        self.assertEqual(sizes,{6,9,12})
        self.assertGreater(len(forms),32)

    def test_shared_routing_and_expiry(self):
        for k in range(24):
            src,hidden,setup=device(k)
            x,=set(range(4)).difference(*setup)
            starts=[(a,) for a in range(4) if a!=x]
            # Recover wiring once from observed effects right after activation.
            old={tuple(trace(src,w+(a,))[-1] for w in starts):a for a in range(4)}
            route=[old[tuple(trace(hidden,w+(x,a))[-1] for w in starts)] for a in range(4)]
            self.assertEqual(sorted(route),list(range(4)))
            self.assertGreaterEqual(sum(a!=b for a,b in enumerate(route)),3)
            length=len(hidden['graph'])//3-1
            for w in starts:
                for seq in product(range(4),repeat=length):
                    for last in starts:
                        actual=trace(hidden,w+(x,)+seq+last)
                        expected=trace(src,w+(x,)+tuple(route[a] for a in seq)+last)
                        self.assertEqual(actual,expected)


if __name__=='__main__':
    unittest.main()
