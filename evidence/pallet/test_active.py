"""Prefix causality on paired synthetic tapes with different future evidence."""
import unittest
from . import host,buy,active
from .records import canonical,digest


class TestAdaptive(unittest.TestCase):
    def test_future(self):
        d=host.device(309,'Keyed')
        def fork(changed):
            def ask(w,j):
                h=host.answer(d,w)
                if changed and j==30:
                    # The next search must see this change. Stop before trying
                    # to fit a deliberately inconsistent synthetic continuation.
                    raise LookupError(w)
                return h
            return buy.collect(0,'active',ask)
        t=fork(False)
        with self.assertRaises(LookupError)as e:
            fork(True)
        self.assertEqual(e.exception.args[0],t['x'][30])
        for j in range(13,32):
            h=t['events'][j]
            self.assertEqual(h['before'],digest(canonical([t['x'][:j],t['y'][:j],t['x'][j]])))
            self.assertEqual(active.menus(j)[h['index']].tolist(),t['x'][j])

    def test_replies(self):
        x=buy.schedule(0,'gauge')[0][:13]
        def decision(g):
            return active.decide(x,[host.answer(host.device(g,'Keyed'),w)for w in x])
        a,p=decision(15)
        b,q=decision(16)
        self.assertEqual(p['menu'],q['menu'])
        self.assertNotEqual(a,b)
        self.assertNotEqual(p['logits'],q['logits'])
        self.assertEqual((a,p),decision(15))
