"""Adverse checks on the extra panel reader, run from the evidence root."""
import unittest
from copy import deepcopy
if __package__:
    from . import extension_check as E
else:
    import extension_check as E


class Checks(unittest.TestCase):
    def test_recipient_guard_and_wrong_wire(self):
        rows=E.W.archive(E.ROOT,'reuse')
        s=rows[4]
        n=E.Native()
        x,y=s['tape']['x'],s['tape']['y']
        items,_=n.bank(x,y)
        r=s['arms']['misleading-guard']
        m=bytes.fromhex(r['message'])
        pick,w=E.decision(items,m,True,x,y)
        self.assertEqual(pick,r['body']['s'])
        self.assertTrue(w['reject'])
        self.assertEqual(pick,s['arms']['absent']['body']['s'])
        with self.assertRaises(AssertionError):
            E.bind(pick,m+b'X')

    def test_corrupt_prefix_and_prediction(self):
        r=E.W.archive(E.ROOT,'late')[4]
        g,k=r['g']+2000,r['k']
        z=E.Context(g,*E.W.world(g,k))
        t=r['tapes']['true']
        a=r['arms']['suppress']
        z.grade(a,t,24)
        with self.assertRaises(AssertionError):
            z.grade(a,t,32)
        forged=deepcopy(a)
        forged['score']['prediction']=''
        with self.assertRaises(AssertionError):
            z.grade(forged,t,24)

    def test_retained_state(self):
        n=E.Native()
        x=E.W.archive(E.ROOT,'service')[4]['steps']['cache']
        t=E.W.archive(E.ROOT,'buy-active')[4]
        p=E.release(n,t,16,'cache',None,x['16'])
        E.release(n,t,20,'cache',p,x['20'])
        with self.assertRaises(AssertionError):
            E.release(n,t,20,'cache',([E.base],p[1]),x['20'])

    def test_separate_forward(self):
        for k in E.W.LAWS:
            s,c=E.W.world(E.W.FIRST,k)
            x=E.W.goals(E.W.FIRST)[0]
            self.assertEqual(E.forecast([s],x)[0].tolist(),E.W.simulate(s,x)[0].tolist())
