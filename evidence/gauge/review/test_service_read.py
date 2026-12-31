"""Small counterexamples and representation checks for the service reader."""
from collections import Counter
import marshal
import unittest
import numpy as np
if __package__:
    from . import service_read as r
else:
    import service_read as r


class ServiceCheck(unittest.TestCase):
    def test_separate_words_and_increment(self):
        rng = np.random.default_rng(314)
        x = r.a.OPEN+rng.integers(36,size=(30,8)).tolist()
        y = [[0,1]*4,[1,0]*4]+rng.integers(2,size=(30,8)).tolist()
        totals = np.zeros((18,21),np.int64)
        for n in (4,8,16,32):
            features = r.slots.advance(x[:n],y[:n],totals)
            all_at_once = r.state.features(x[:n],y[:n])[0]
            self.assertTrue(np.array_equal(features.numpy(),all_at_once.numpy().reshape(18,23)))
        with self.assertRaises(ValueError):
            r.slots.advance(x,y,totals)

    def test_slots(self):
        x = r.a.OPEN*4
        y = [[0]*8,[1]*8]*4
        for m,skip,counts in (('memo',[14,17],[4,5]),('retained',[0,17],[18,18]),
                              ('erased',[0,0],[0,0])):
            replay = r.slots.Replay(m,None)
            log = Counter()
            for n,s,h in zip((4,8),skip,counts,strict=True):
                features = r.state.features(x[:n],y[:n])[0].numpy()
                fields = dict(features=r.a.sha(features.tobytes()),prefix=r.a.sha([x[:n],y[:n]]),
                    skipped=s,storage=r.slots.charge_storage(m,range(h)),program=dict(raw=''),
                    continuous=[0]*54)
                replay.step(x[:n],y[:n],fields,log)
            self.assertEqual(log['observed_previous'],0)
            self.assertEqual(log['previous'],0 if m=='erased' else 17)
            self.assertEqual(log['same_request'],14 if m=='memo' else 0)

    def test_storage(self):
        for m in ('retained','memo','incremental','erased'):
            obj = dict(n=8,sum=bytes(18*21*4))
            if m in ('retained','memo'):
                obj['cache'] = {(i if m=='retained' else None,bytes([i])*92):bytes(4*48*4)
                                for i in range(18)}
            self.assertEqual(len(marshal.dumps(obj,4)),r.slots.charge_storage(m,range(18)))

    def test_whole_storage(self):
        obj = {}
        prev = 0
        for n in (4,8,16,32):
            key = bytes(40*n)
            def code(j):
                return f'{100*n+j:064d}'
            p = dict(raw='.'*(500+n),nodes=14,cells=1,units=14652,output=1,sha=code(0),
                     weights=[[1,0,2] for _ in range(18)])
            obj[key] = dict(program=p,bytes=59800,continuous=[i/2 for i in range(54)],
                 delivery=code(1),edit=37,features=code(2),head=[1/n,2/n],nominated=60,
                 prefix=code(3),scores=code(4),skipped=0)
            prev = r.slots.charge_storage('whole',{},prev,len(key),len(p['raw']))
            self.assertEqual(len(marshal.dumps(obj,4)),prev)

    def test_cumulative_cap(self):
        fee = dict(cpu=5.,wall=8.,kib=512*1024)
        self.assertTrue(r.eligible(True,fee,2**20))
        self.assertFalse(r.eligible(False,fee,1))
        self.assertFalse(r.eligible(True,fee,2**20+1))
        self.assertFalse(r.eligible(True,dict(fee,kib=fee['kib']+1),1))
        self.assertFalse(r.eligible(True,r.add(fee,fee),1))


if __name__=='__main__':
    unittest.main()
