import unittest
from lab import g2_live as live
from lab.scoped import context, mask
from . import document


class Live(unittest.TestCase):
    def test_fresh(self):
        m = mask(document.references()[-1])
        self.assertNotIn(m, live.enumerate_syntax())
        self.assertIn(m, live.grammar().trees)
        self.assertEqual(len(live.grammar().trees),len(set(live.grammar().trees)))
        self.assertEqual(live.classes([0,1]*96),[0,1])

    def test_choice(self):
        a = live.start(document.examples(14, 0))
        b = live.start(document.examples(15, 1))
        self.assertEqual(a.history,b.history)
        self.assertEqual(live.plan(a,'information',None),live.plan(b,'information',None))
        self.assertEqual(len(a.history),8)
        with self.assertRaises(ValueError):
            live.start([(w,y,i) for i,(w,y) in enumerate(document.examples(14,0))])

    def test_consumption(self):
        log = []
        def ask(x):
            self.assertTrue(log)
            self.assertEqual(context(x), log[-1]['x'])
            return document.buy(15, x)
        result = live.run(document.examples(15,0), ask, log.append, 'information')
        self.assertEqual(len(log),24)
        self.assertEqual(len(result['data']),32)
        self.assertEqual(result['freeze'], result['snapshots'][16]['tree'])
        self.assertEqual(log[0]['n'],8)
        self.assertEqual(log[-1]['n'],31)
