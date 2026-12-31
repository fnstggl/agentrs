"""Synthetic fixtures and rejection probes for the receiver grade audit."""
import unittest
from copy import deepcopy

if __package__:
    from . import grade_check as c
else:
    import grade_check as c


def tape(words,y,stats):
    events = [dict(before=c.sha([words[:n],y[:n],w,s]),stats=s) for n,(w,s) in enumerate(zip(words,stats))]
    return dict(x=words,y=y,events=events,bill=c.p.charges(words))


def fixed_trial():
    x = c.fixed()
    y = [1,1]+[0]*30
    base = c.p.LINEAR
    graph = dict(model=base,**c.p.machine(c.wire(base))[2])
    data = dict(tape=tape(x,y,[{}]*32),locks={})
    truth = c.read(base,c.p.fresh(0))
    for n in (16,32):
        # Zero residual structural support is a synthetic accounting fixture.
        stats = {label:dict(paid=n,scale=scale,complete=True,linear=True,route=False,
                   count=0,by_mode=[0,0],sign=0,prior_units=2*c.UNIT,draws=0,
                   proposals=0,ranked=0,check_draws=0,deliveries=0)
                 for label,scale in [('prior',1),('extended',4)]}
        data['locks'][str(n)] = dict(graphs={name:deepcopy(graph) for name in c.ARMS},
                                      prefix=c.sha([x[:n],y[:n]]),stats=stats)
    grades = {}
    for n in (16,32):
        card = dict(answers=truth,sha=graph['sha'],paid=[0,n],sign=0,parts=[64]*4,
                    hits=256,focus=0,short=True,full=True,mode=True,approve=True,renew=True)
        grades[n] = dict(lock=c.sha(data['locks']),truth=c.sha(truth),split=0,
                         scores={f'{name}-{t}':deepcopy(card) for name in c.ARMS for t in (16,32) if t<=n})
    return data,grades


class GradeChecks(unittest.TestCase):
    def test_route(self):
        words = c.OPEN+[c.probe(i^24,0) for i in range(30)]
        replies = [1,0]+[int(not i&2) for i in range(30)]
        stats = [{},{}]+[dict(action=i,ranked_queries=1,paid=i+2,linear=False,route=True,sign=0,
                      count=0,by_mode=[0,0],prior_units=c.UNIT,complete=True,
                      one_units=v*c.UNIT,entropy_bits=0) for i,v in enumerate(replies[2:])]
        def replay():
            return c.record_tape('entropy','route',tape(words,replies,stats),{})
        self.assertEqual(replay(),c.UNIT)
        stats[-1]['one_units'] = c.UNIT-stats[-1]['one_units']
        with self.assertRaisesRegex(ValueError,'outside prior'):
            replay()

    def test_commissioning_and_billing(self):
        x = c.fixed()
        r = tape(x,[1,1]+[0]*30,[{}]*32)
        c.record_tape('fixed','keep',r,{})
        self.assertEqual((r['bill']['deliveries'],r['bill']['retries']),(90,14))
        for field,value in [('before','wrong'),('stats',{'late':0})]:
            altered = deepcopy(r)
            altered['events'][20][field] = value
            with self.assertRaises(ValueError):
                c.record_tape('fixed','keep',altered,{})
        r['bill']['resets'] -= 1
        with self.assertRaisesRegex(ValueError,'bill'):
            c.record_tape('fixed','keep',r,{})
        x[-1][-1] ^= 1
        with self.assertRaisesRegex(ValueError,'immutable'):
            c.p.charges(x)

    def test_behavior(self):
        a,d = c.p.A,c.p.D
        def compare(left,right):
            return c.resolution(c.wire(left),0,c.wire(right),0)
        self.assertEqual(compare(['latch',a,d],['recheck',a,d]),6)
        self.assertEqual(compare(['latch',a,a],['recheck',a,a]),0)
        alt = deepcopy(a)
        alt[1][1] = 0
        self.assertEqual(compare(['latch',a,alt],['recheck',a,alt]),4)
        self.assertEqual(compare(['latch',a,d],c.p.LINEAR),2)
        self.assertEqual(compare(c.p.LINEAR,c.ROUTE),1)
        self.assertEqual(c.rate([0,1],[0,0]),(0,[1,1]))

    def test_frozen_and_fresh(self):
        data,grades = fixed_trial()
        def replay():
            return c.audit('fixed',0,'keep',data,grades,{},{})
        self.assertEqual(len(replay()),12)
        changed = grades[32]['scores']['extended-16']
        changed['answers'][10] ^= 1
        with self.assertRaisesRegex(ValueError,'grade'):
            replay()
        changed['answers'][10] ^= 1
        changed['short'] = False
        with self.assertRaisesRegex(ValueError,'grade'):
            replay()
        changed['short'] = True
        data['locks']['16']['graphs']['prior']['cells'] -= 1
        with self.assertRaisesRegex(ValueError,'graph'):
            replay()


if __name__=='__main__':
    unittest.main()
