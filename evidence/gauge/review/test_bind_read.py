"""Adverse cases for the transfer reader."""
import unittest
import json
from copy import deepcopy
import numpy as np
from gauge.review import preserve_read

if __package__:
    from . import bind_read as b
else:
    import bind_read as b


class Binding(unittest.TestCase):
    def test_packets(self):
        self.assertEqual(b.port(None,13),13)
        for i in range(72):
            p = b.encode(b.edits.decode(i)).decode()
            self.assertEqual((len(p),b.port(p,7)),(9,i))
        for p in ('[0,1,2,0]','[0,3,0,1]','[1,0,0,0,1]','[0,true,0,0]','[0, 0,0,0]'):
            with self.assertRaises(ValueError):
                b.port(p,0)

    def test_other_and_wrong(self):
        f = dict(edit=[3,1,0,0],sha='f',cost={})
        c = dict(edit=[2,0,1,1],sha='c',cost={})
        d = {(0,'Filter'):f,(0,'Flux'):c}
        p = b.messages(0,'Filter',d)['wires']
        self.assertEqual(p['wrong'],'[3,1,1,0]')
        self.assertEqual(p['misleading'],'[2,0,1,1]')
        self.assertEqual(b.messages(0,'Flux',d)['wires']['wrong'],'[2,2,0,1]')
        self.assertEqual(p['restored'],p['intact'])

    def test_recurrence_and_bad_output(self):
        params = np.arange(-27,27).reshape(18,3)
        entry,ref = preserve_read.expected(params,1)
        np.testing.assert_array_equal(b.read_graph(entry,params),ref)
        bad = deepcopy(entry)
        bad['raw'] = bad['raw'].replace('["affine",11,1,0]','["affine",11,-1,0]')
        raw = bad['raw'].replace('@product@',b.tables()[0].decode()).replace('@curve@',b.tables()[1].decode())
        bad['sha'] = b.sha(raw.encode())
        with self.assertRaises(ValueError):
            b.read_graph(bad,params)

    def test_changed_parameters(self):
        g = b.FIRST
        earlier = b.src.hidden(g-20000,'Flux')
        current = b.src.hidden(g,'Flux')
        actual = b.subject(g,'Flux')
        self.assertEqual(actual[-1],-earlier[-1])
        self.assertEqual(actual[0][-1],4)
        self.assertEqual(actual[0][:-1],tuple(np.roll(current[0][:-1],-(1+g%7))))
        self.assertEqual(actual[1:4],current[1:4])

    def test_meter(self):
        v = b.combine([dict(cpu=.1,wall=.15,kib=12),dict(cpu=.2,wall=.35,kib=8)])
        self.assertAlmostEqual(v['cpu'],.3)
        self.assertEqual(v['kib'],12)
        self.assertFalse(b.src.cost(dict(v,kib=524289),5))


if __name__=='__main__':
    unittest.main()
