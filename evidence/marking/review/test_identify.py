import unittest
from random import Random
if __package__:
    from . import identify_check as m
else:
    import identify_check as m

p = m.p


class Test(unittest.TestCase):
    def test_class_and_state(self):
        self.assertEqual(m.local(),144)
        self.assertEqual(len(m.states(m.S)),6)
        self.assertEqual(len(m.states(m.C)),6)
        self.assertIsNone(m.distinguish()['symmetric']['example'])

    def test_finite_and_long(self):
        rng = Random(8923)
        for law in (m.S,m.C):
            for n in (8,24,50):
                for _ in range(15):
                    assignment = rng.sample(range(12),9)
                    w = [rng.randrange(4096) for _ in range(n)]
                    self.assertEqual(m.run(law,assignment,w)[1],m.symbols(law,assignment,w))

    def test_displays_and_aliases(self):
        for flip in (0,1):
            for e in range(12):
                perm = [j for j in range(12) if j!=e][:8]+[e]
                report = p.probe(lambda x:m.symbols('Rewire',perm,x,flip))
                proof = report['proof']
                self.assertEqual(proof['solved'],3)
                self.assertEqual(proof['law'],('Invert' if flip else 'Keep') if e==0 else 'Rewire')
                self.assertEqual(proof['assignment'][8],e)
                self.assertEqual(proof['flip'],flip)
        self.assertEqual(m.count(32)['actions'],832)

    def test_frozen_actions(self):
        for mode in (m.S,m.C):
            for sign in (0,1):
                seen = []
                def ask(word):
                    self.assertEqual(len(word),8)
                    if len(seen)<2:
                        self.assertEqual(word,[len(seen)*4095]*8)
                    seen.append(word.copy())
                    return m.symbols(mode,m.BASE,word,sign)
                d = p.probe(ask)
                self.assertEqual(d['x'],seen)
                self.assertEqual(len(seen),32)
                self.assertEqual(d['proof']['assignment'],list(m.BASE))
                self.assertEqual(p.fit(seen,d['y']),d['proof'])
                altered = [w[:] for w in seen]
                altered[-1][0] ^= 1
                with self.assertRaises(ValueError):
                    p.fit(altered,d['y'])

    def test_bad_reply(self):
        for reply in ([0]*7,[2]*8,[False]*8,[0,1]*4):
            with self.assertRaises(ValueError):
                p.probe(lambda x:reply)


if __name__=='__main__':
    unittest.main()
