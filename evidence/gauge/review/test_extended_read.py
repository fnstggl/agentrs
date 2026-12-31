"""Synthetic malformed records for the gauge endpoint review."""
import unittest
from collections import Counter
from copy import deepcopy
import numpy as np
from gauge.review import preserve_read as p,induct_state as h,monitor_math as a
if __package__:
    from . import extended_work as w
else:
    import extended_work as w


def fabricated():
    s=w.s
    g=917051
    hidden=s.hidden(g,'Filter')
    draw=s.stream(g+100000)
    x,y,log=[],[],[]
    for i in range(32):
        j=(i-2)%8
        m=w.menu(j)
        choice=None if i<2 else 10 if i<6 else 3
        token=m[choice] if i>=2 else s.OPEN[i]
        details={} if i<6 else dict(menu=s.sha(m),values=[float(k in (3,6)) for k in range(16)])
        msg=dict(offer=choice,word=token,context=s.sha([x,y]),prediction=[.5]*8,detail=details)
        bits=s.reply(hidden,token,draw.random(8))
        log.append(dict(message=msg,seal=s.sha(msg),reply=s.sha(bits)))
        x.append(token)
        y.append(bits)
    tape=dict(g=g,k='Filter',x=x,y=y,sha=s.sha([x,y]),orders=log,
              prices={str(n):s.bill(n) for n in (16,32)})
    return tape


def check(t):
    d={k:v for k,v in t.items() if k not in ('g','k','cost')}
    rep=dict(sha=t['sha'],actions=0,seal=w.s.sha(d))
    stats=Counter()
    w.order_log(t,rep,'horizon',stats)
    return stats


class Extended(unittest.TestCase):
    def test_order(self):
        x=fabricated()
        self.assertEqual(check(x)['ties'],26)
        z=deepcopy(x)
        z['prices']['16']['actions']+=1
        with self.assertRaises(ValueError):
            check(z)
        z=deepcopy(x)
        m=z['orders'][25]['message']
        m['detail']['values'][2]=1.
        z['orders'][25]['seal']=w.s.sha(m)
        with self.assertRaises(ValueError):
            check(z)

    def test_response(self):
        tape=fabricated()
        tape['y'][-1][-1]^=1
        tape['orders'][-1]['reply']=w.s.sha(tape['y'][-1])
        tape['sha']=w.s.sha([tape['x'],tape['y']])
        with self.assertRaises(ValueError):
            check(tape)

    def test_sham(self):
        weights=np.arange(54).reshape(18,3)-28
        changed,sgn=h.controls(weights,'sham')
        base,ref=p.expected(weights,1)
        other,new=p.expected(changed,sgn)
        self.assertEqual(other['units'],base['units'])
        self.assertTrue(np.array_equal(ref,new))
        with self.assertRaises(ValueError):
            p.transition(other,changed,1)
        with self.assertRaises(ValueError):
            p.transition(dict(other,units=14615),changed,sgn)

    def test_eligibility(self):
        f=dict(cpu=5.,wall=100.,kib=524288)
        self.assertTrue(a.cost(f,5))
        self.assertFalse(a.cost(dict(f,cpu=5.001),5))
        self.assertFalse(a.cost(dict(f,kib=524289),5))

    def test_pairwise(self):
        self.assertEqual(w.effect([.6,.7,.8],[.7,.7,.5]),[6.6666667,1,1])


if __name__=='__main__':
    unittest.main()
