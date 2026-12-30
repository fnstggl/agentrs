import unittest
from collections import Counter
import numpy as np
from lab.patch_probe import behavior,gains,pool,replies,encode,ask_next
from lab.patch_editor import Programs
from lab.patch_search import stack
from .practice import experience
from .probes import purchase
from .screen import run


class Test(unittest.TestCase):
    def test_numbers(self):
        rng=np.random.default_rng(3)
        for n in [1,2,7,128]:
            codes=rng.integers(100,size=(100,n))
            np.testing.assert_array_equal(gains(codes),[
                sum(k*(n-k) for k in Counter(x).values()) for x in codes])

    def test_minimal(self):
        self.assertEqual(behavior([[1]*4,[0]*4],[3,3],[1,1],Counter()),
                         behavior([[0]*4],[3],[1],Counter()))
        self.assertNotEqual(behavior([[1]*4,[0]*4],[3,3],[1,2],Counter()),
                            behavior([[0]*4],[3],[1],Counter()))

    def test_codes(self):
        b=stack([Programs.start(experience(0,0)[0])]*2)
        work=Counter()
        found=replies(b,b.lamp,work)
        self.assertEqual(work['advance'],2*5460)
        for i,w in enumerate(pool()):
            self.assertEqual(found[i].tolist(),[encode(run(b.model(j),w)) for j in range(2)])
        f=ask_next(b,b.lamp,[],7)
        self.assertEqual((f['unique'],f['short']),(1,0))
        self.assertEqual(f,ask_next(b,b.lamp,[],7))

    def test_restart(self):
        from .teach import Credit
        import torch
        torch.manual_seed(71)
        a,rows,_=experience(0,3)
        net=Credit().eval()
        def answer(w):
            return run(a,w)
        first=purchase(a,rows[:12],answer,11,net)
        again=purchase(a,rows[:12],answer,11,net)
        self.assertEqual(first,again)
        self.assertEqual(len(first['events']),4)
        self.assertEqual(len({tuple(w) for w,y in rows[8:12]+first['rows']}),8)


if __name__=='__main__':
    unittest.main()
