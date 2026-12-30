import unittest
from copy import deepcopy
from itertools import product
from lab.distinctions import History,propose,predict
from lab.edge_challenge import run,separate
from lab.worlds.edit_window import device,truth
from lab.distinction_check import stamp
from lab.edge_check import check_event,view

class Checks(unittest.TestCase):
    def test_different_futures(self):
        h=History()
        h.learn([0,2],[0,1,2])
        h.learn([1,2],[0,1,3])
        self.assertEqual(h.witnesses()[(0,),(1,)],(2,))
        for g,y in propose(h,'check'):
            self.assertNotEqual(g[0][0],g[0][1])
            self.assertEqual(predict((g,y),[1,2]),[0,1,3])

    def test_atomic_rejection(self):
        h=History()
        h.learn([0,2],[0,1,2])
        initial=deepcopy(vars(h))
        with self.assertRaises(ValueError):h.learn([0,2,1],[0,1,1,1])
        self.assertEqual(initial,vars(h))

    def test_minimal_word(self):
        g=[[1,0,0,0],[1,1,2,1],[2]*4]
        a=(g,[0,0,1])
        b=(g,[0,0,2])
        self.assertEqual(separate(a,b),(0,2))
        self.assertIsNone(separate(a,b,limit=1))
        self.assertIsNone(separate(a,a))

    def test_host(self):
        for kind in ('overwrite','insert','erase','keep','relabel'):
            _,ask=device(81001,kind)
            t=truth(81001,kind)
            for w in product(range(4),repeat=5):
                self.assertEqual(view((t['graph'],t['labels']),w),ask(w))

    def test_rebuild_order(self):
        d,ask=device(81001,'insert')
        a,b=History(),History()
        for w in d:a.learn(w,ask(w))
        for w in reversed(d):b.learn(w,ask(w))
        self.assertEqual(a.bad,b.bad)
        self.assertEqual(propose(a,'a'),propose(b,'a'))

    def test_false_witness(self):
        d,ask=device(82001,'overwrite')
        first=[(w,ask(w)) for w in d]
        r=run(first,ask,82001,'challenge')
        import json
        event=json.loads(json.dumps(r['events'][0]))
        check_event(event,first,82001,0,'challenge')
        self.assertTrue(event['before']['witness'])
        event['before']['witness'][0]=[0]*11
        event['stamp']=stamp(event['before'])
        with self.assertRaises(AssertionError):check_event(event,first,82001,0,'challenge')
