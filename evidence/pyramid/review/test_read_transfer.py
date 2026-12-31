"""Negative and identity checks on the public exchange archives."""
import json
from pathlib import Path
import unittest
if __package__:
    from . import read_transfer as rd
else:
    import read_transfer as rd


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ('receiver-orders', 'receiver-goals', 'receiver-fit', 'messages')
        cls.tapes, cls.goals, cls.fits, cls.messages = [
            rd.inputs(Path('pyramid'), name, {}) for name in names]

    def test_commit(self):
        t, g = self.tapes[4], self.goals[4]
        with self.assertRaises(ValueError):
            rd.buying(dict(t, binding=rd.W), g)
        with self.assertRaises(ValueError):
            rd.buying(dict(t, log=t['log'][::-1]), g)
        with self.assertRaises(ValueError):
            rd.buying(dict(t, prices=rd.price(5)), g)

    def test_roles(self):
        i = 3
        p = self.tapes[i]['binding']
        a = self.fits[i]['arms']['32-intact']
        self.assertEqual(rd.restored(a['raw'], p), a['spec'])
        self.assertNotEqual(rd.restored(a['raw'], rd.W), a['spec'])
        d = json.loads(a['raw'])
        d['initial'][0] = 1
        with self.assertRaises(ValueError):
            rd.restored(rd.raw(d).decode(), p)

    def test_tap(self):
        t, g = self.tapes[2], self.goals[2]
        x, z, _, _, rule, _ = rd.buying(t, g)
        self.assertEqual(rule, self.fits[2]['arms']['stars']['spec'])
        self.assertEqual(rule['kind'], 'tap')
        self.assertEqual(rd.payload(rule), bytes(rd.W))
        with self.assertRaises(ValueError):
            rd.stars(x[:4]+x[4:][::-1], z)

    def test_packet(self):
        i = 3
        x, z, _, _, rule, work = rd.buying(self.tapes[i], self.goals[i])
        def data(j):
            return {int(n): bytes.fromhex(v['data']) for n, v in self.messages[j]['packets'].items()}
        a, b = data(i), data(i+5)
        f = self.fits[i]
        rd.select(x, z, rule, work, f, a, b)
        with self.assertRaises(ValueError):
            rd.select(x, z, rule, work, f, b, a)
        with self.assertRaises(ValueError):
            rd.select(x, z, rule, work, dict(f, cold='library'), a, b)
        with self.assertRaises(ValueError):
            rd.select(x, z, rule, work, dict(f, fee=dict(f['fee'], wall=5.0)), a, b)


if __name__ == '__main__':
    unittest.main()
