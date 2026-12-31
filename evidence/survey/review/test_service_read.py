"""Synthetic checks for deadline failure, state reuse and spatial boundaries."""
import marshal
import unittest
from unittest.mock import patch
import numpy as np
import torch

from survey.review import train_read as fit
if __package__:
    from . import service_state as st, service_read as reader
else:
    import service_state as st, service_read as reader


def fee(t,kib=1024):
    return dict(cpu=t,wall=t,kib=kib)


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.params = {k:q.detach() for k,q in zip(fit.NAMES,fit.tensors(88),strict=True)}
        rng = np.random.default_rng(851)
        labels = rng.integers(-1,2,size=(1,576),dtype=np.int8)
        cls.planes = st.net.frames(labels,4)

    def test_deadline(self):
        at_limit = dict(cost=fee(2),total=fee(5,524288),ok=True)
        self.assertTrue(reader.eligibility(fee(3,524288),fee(10),at_limit)[1])
        late = dict(cost=fee(2),total=fee(5.5),ok=False)
        self.assertFalse(reader.eligibility(fee(3.5),fee(1),late)[1])
        bad = dict(cost=fee(2),total=fee(5,524289),ok=False)
        self.assertFalse(reader.eligibility(fee(3,524289),fee(1),bad)[1])
        with self.assertRaises(ValueError):
            reader.eligibility(fee(3.5),fee(1),dict(late,ok=True))
        with self.assertRaises(ValueError):
            reader.eligibility(fee(3,524288),fee(10.1),at_limit)

    def test_tiles(self):
        reference = st.net.forward(self.params,self.planes)
        for tile in (True,False):
            cache = {}
            first,log = st.tile_or_frame(self.params,self.planes,cache,tile)
            self.assertEqual(log['old'],0)
            self.assertEqual(log['requests'],40 if tile else 10)
            np.testing.assert_allclose(first,reference,rtol=0.,atol=2.e-6)
            saved = st.store(cache)
            second,again = st.tile_or_frame(self.params,self.planes,marshal.loads(saved),tile)
            self.assertEqual(again['old'],again['requests'])
            self.assertEqual(again['new'],0)
            np.testing.assert_array_equal(second,first)

    def test_erasure(self):
        plan = None,([(0,0,0,0)],np.array([0]),self.planes)
        args = ('erased',None,None,plan,self.params,'synthetic')
        model,stats,loaded,empty = st.request(*args,False,b'')
        other,after,_,saved = st.request(*args,loaded,empty)
        self.assertTrue(loaded and stats['loaded'] and not after['loaded'])
        self.assertEqual((empty,saved),(b'',b''))
        self.assertEqual(after['old'],0)
        self.assertEqual((model,stats['logits']),(other,after['logits']))

    def test_component_cycle(self):
        x = st.a.OPENING+[[8]+[0,2]*6]*2
        y = np.ones((4,12),int)
        graph = st.parent_forest(x,y,(0,0,0,0))
        self.assertEqual(graph[8:10],[9,9])
        y[2,1] = -2
        with self.assertRaisesRegex(ValueError,'inconsistent parity'):
            st.parent_forest(x,y,(0,0,0,0))

    def test_trim(self):
        cache = {i:bytes([i])*100 for i in range(40)}
        with patch.object(st,'MAX_BYTES',1250):
            body = st.store(cache)
            self.assertLessEqual(len(body),st.MAX_BYTES)
        self.assertEqual(list(marshal.loads(body)),list(range(32,40)))


if __name__=='__main__':
    unittest.main()
