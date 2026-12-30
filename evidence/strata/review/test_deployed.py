"""Event-register fixtures independent of training or archived checkpoints."""
import unittest
if __package__:
    from . import deployed as d
else:
    import deployed as d
import numpy as np


def fixtures():
    address=np.zeros(193,dtype=int)
    address[0]=1
    t=np.zeros((8,193),np.uint8)
    t[0,0]=240
    spec=d.compact(address,t)
    other=address*7
    return dict(learned=spec,sham=d.compact(other,t[d.PERM]),restore=spec,
                cut=d.compact(np.zeros_like(address),t),static=d.dense(t[0,:192]/240))


class Deployment(unittest.TestCase):
    def test_cut(self):
        p=fixtures()
        self.assertEqual(d.intervention(p),1)
        q=[[0,0,192,0],[0,192,0,192],[0,0,0,0],[0,1,0,1]]
        for name,plan in p.items():
            expected=[3,2,4,2] if name in ("cut","static") else [2,2,1,2]
            code=d.build_vm(plan)
            self.assertEqual(d.evaluate(code,q)[0].tolist(),expected)
            self.assertEqual(d.direct(d.matrix(plan),q).tolist(),expected)
        self.assertEqual(d.build_vm(p["learned"]),d.build_vm(p["restore"]))
        self.assertNotEqual(d.build_vm(p["learned"]),d.build_vm(p["cut"]))

    def test_tampering(self):
        p=fixtures()
        p["cut"]=p["learned"]
        with self.assertRaisesRegex(ValueError,"state cut"):
            d.intervention(p)
        p=fixtures()
        p["sham"]=p["learned"]
        with self.assertRaisesRegex(ValueError,"relabeling"):
            d.intervention(p)
        p=fixtures()
        p["restore"]=p["cut"]
        with self.assertRaisesRegex(ValueError,"restoration"):
            d.intervention(p)

    def test_reset_and_budget(self):
        p=fixtures()["learned"]
        p["address"][192]=1
        with self.assertRaisesRegex(ValueError,"transitions"):
            d.read_register(p)
        p["address"][192]=0
        p["address"][5]=8
        with self.assertRaisesRegex(ValueError,"transitions"):
            d.read_register(p)

    def test_same_inputs_conflicting_optima(self):
        # Parity banks with the same one- and two-site marginals.
        banks=[[],[]]
        for i in range(8):
            curve=[5+((i>>j)&1) for j in range(16)]
            banks[i.bit_count()%2].append([curve,curve,1])
        features=[d.moments(p,[1]*4) for p in banks]
        for s,t in zip(*features):
            self.assertTrue(np.array_equal(s,t))
        query=[4,0,16,0,28,0]*8
        modes=[]
        for p in banks:
            answers=[d.reading(z,query) for z in p]
            self.assertEqual(sum(answers),48)
            modes.append(int(np.bincount(answers).argmax()))
        self.assertEqual(modes,[8,16])


if __name__=="__main__":
    unittest.main()
