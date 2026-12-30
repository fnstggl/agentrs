import json
import unittest
import numpy as np
from . import host,relay,transport,features,project


class Test(unittest.TestCase):
    def test_slots(self):
        w=np.zeros(84)
        w[[1,33,77]]=[.5,-.1,.1]
        a=relay.transmit(project.quantize(w))
        b=relay.transmit(project.quantize(-2*w))
        self.assertEqual(a,b)
        self.assertEqual([len(edge) for edge in json.loads(a)],[3,3,3])
        self.assertEqual(relay.bind(a,list(range(8))),[1,33,77])
        with self.assertRaises(ValueError):
            relay.bind(a,[0]*8)

    def test_fresh(self):
        for h in range(6123,6126):
            for k in ('same','handoff'):
                key,z,names,paid,spec=transport.counterpart(h,k,'aligned')
                self.assertEqual(len(paid),8)
                self.assertEqual(sorted(json.loads(spec)),sorted([a[:3] for a in host.draw(h)[k][0]]))
                g,note=relay.recipient(paid,names,spec)
                self.assertEqual(note['used'],sorted(features.INDEX[tuple(a[:3])] for a in z))
                self.assertEqual(relay.recipient(paid,names,None)[0],
                                 relay.recipient(paid,names,b'[]')[0])
                if g:
                    self.assertLessEqual(np.count_nonzero(g['edges']),6)


if __name__=='__main__':
    unittest.main()
