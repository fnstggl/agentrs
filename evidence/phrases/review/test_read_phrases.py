"""Mutation tests on the release, receipt and grade readers."""
from collections import Counter
from pathlib import Path
import json
import unittest
import numpy as np

if __package__:
    from . import read_phrases as r, read_projection as p
else:
    import read_phrases as r, read_projection as p


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def archive(name):
            return r.load(Path('phrases'),name+'-rival',{})
        cls.fixed = archive('base')
        cls.record = archive('tapes')[3]
        cls.repeat = archive('repeat')[3]
        cls.bank = archive('group')[3]['log']['16']
        m,k,s,_ = r.b.fixture(cls.record['g'])
        cls.environment = r.b.rules(m,k,s)[3]

    def test_raw(self):
        for i in (3,4):
            original = self.fixed[i]['arms']['oracle']
            d = json.loads(original['raw'])
            self.assertEqual(r.recover(original['raw']),original['spec'])
            d['nodes'][10][2][51] ^= 1
            with self.assertRaises(ValueError):
                r.recover(r.raw(d).decode())
            d = json.loads(original['raw'])
            d['nodes'][-1][2] = 1
            with self.assertRaises(ValueError):
                r.recover(r.raw(d).decode())
        # Key with its glyph equal to a cost shares the constant.
        key = self.fixed[22]['arms']['oracle']
        self.assertEqual(r.recover(key['raw']),dict(kind='key',glyph=4))
        self.assertEqual(key['nodes'],5)

    def test_buyer(self):
        t, a = self.record, self.repeat
        self.assertTrue(r.purchased(t,a,'rival',self.environment))
        with self.assertRaises(ValueError):
            r.purchased(t,dict(a,actions=1),'rival',self.environment)
        with self.assertRaises(ValueError):
            r.purchased(dict(t,sha='other'),a,'rival',self.environment)
        with self.assertRaises(ValueError):
            r.purchased(dict(t,prices={'16':r.b.price(32)}),a,'rival',self.environment)
        d = json.loads(r.raw(t))
        d['log'][2]['before'] = d['log'][1]['before']
        altered = r.sig({j:d[j] for j in ('x','y','prices','sha','log')})
        with self.assertRaises(ValueError):
            r.purchased(d,dict(a,replay=altered),'rival',self.environment)

    def test_projection(self):
        x = self.record['x'][:16]
        y = self.record['y'][:16]
        p.verify(self.bank,'group',x,y,Counter())
        for k in ('pick','duplicates','proxy_frames'):
            with self.assertRaises(ValueError):
                p.verify(dict(self.bank,**{k:self.bank[k]+1}),'group',x,y,Counter())
        entry = json.loads(r.raw(self.bank))
        entry['bank'][0][1] += 1
        with self.assertRaises(ValueError):
            p.verify(entry,'group',x,y,Counter())
        answers = np.asarray([[1,2,1],[1,1,3],[4,2,1]])
        counts = [sum(int((a==b).sum()) for b in answers) for a in answers]
        self.assertEqual(p.agreement(answers),counts)

    def test_head_and_caps(self):
        z = np.full((128,44),4,int)
        paid = z[:16,:28]
        t = r.grades(paid,z,-paid,-z,True)
        self.assertEqual((t['head'],t['hits'],t['whole'],t['inverse']),(-1,5632,128,0))
        u = r.grades(paid,z,-paid,-z,False)
        self.assertEqual((u['hits'],u['final'],u['whole'],u['paid_wrong']),(0,0,0,0))
        c = dict(cpu=5,wall=6,kib=524288)
        self.assertTrue(r.allowed(c))
        self.assertFalse(r.allowed(dict(c,cpu=5.01)))
        self.assertFalse(r.allowed(dict(c,kib=524289)))


if __name__ == '__main__':
    unittest.main()
