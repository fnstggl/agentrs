"""Local fixtures with no dependencies on the archived grades."""
from copy import deepcopy
import unittest
import numpy as np

if __package__:
    from . import rollup_check as q
else:
    import rollup_check as q

m = q.m


class Challenge(unittest.TestCase):
    def test_ticks(self):
        v = np.array([[3,1,-2,3],[-1,-3,2,0]])
        correct = {'lag':[[0,3,1,-2],[0,-1,-3,2]],'delta':[[3,-2,-3,5],[-1,-2,5,-2]],
                   'sum3':[[3,4,2,2],[-1,-4,-2,-1]],'min3':[[3,1,-2,-2],[-1,-3,-3,-3]],
                   'max3':[[3,3,3,3],[-1,-1,2,2]]}
        for op,expected in correct.items():
            self.assertEqual(m.window(op,v).tolist(),expected)
        self.assertEqual(m.orientation(v,v*0),(1,[15,15]))
        x = np.repeat(v[...,None],6,axis=-1)
        _,body = q.image(['min3',['sum3',2]])
        self.assertEqual(m.d01(body,x).tolist(),[[3,3,2,2],[-1,-4,-4,-4]])
        with self.assertRaises(ValueError):
            m.d01(dict(body,nodes=[['unknown']]),x)

    def test_fixed(self):
        x = np.array(m.draw(390100,16))
        expected = ['sub',['lag',1],3]
        y = -m.arithmetic(expected,x)
        names,stats = m.short(x,y)
        self.assertEqual(names['fixed'],expected)
        self.assertEqual(stats['tried'],2340)
        self.assertEqual(stats['losses'][-1][1],0)
        self.assertEqual((m.population(2),m.population(3)),(15450,89970))

    def test_survivors(self):
        # A synthetic counter receipt illustrating the limits of aggregate checks.
        x = np.array(m.blind('dense',390101))[:16]
        info = dict.fromkeys(('attempts','rejected','duplicates','evaluations','merge_skips',
                              'nodes','windows',*q.CATEGORIES,'retained','profiles',
                              'profile_nodes','exact_hits','restarts','rounds','contexts'),0)
        info.update(attempts=15450,enumerated=15450,evaluations=15450,profiles=1,profile_nodes=1,
                    exact_hits=1,scale=1,complete=False,nodes=70000,node_rows=128*70001,
                    survivors=[0],signs=[-1],costs=[0])
        y = -x[...,0]
        q.survivors(info,x,y)
        for label,bad in [('signs',[1]),('costs',[1]),('attempts',15451),('node_rows',0),
                          ('complete',True),('scale',10),('exact_hits',0),('survivors',[6])]:
            with self.assertRaises(ValueError):
                q.survivors(dict(info,**{label:bad}),x,y)
        bad = dict(info,profiles=2,profile_nodes=2,node_rows=128*70002,
                   survivors=[0,0],signs=[-1,-1],costs=[0,0])
        with self.assertRaisesRegex(ValueError,'profile'):
            q.survivors(bad,x,y)

    def test_log(self):
        g = 390102
        fixture = dict(survivors=[0,1],costs=[0,1],signs=[-1,1])
        bank = {str(i):fixture for i in (8,12,16,24,32)}
        x = m.blind('dense',g)[:8]
        event = {}
        for n in (8,12,16,24):
            offers,event[str(n)] = q.block(g,n,fixture)
            x.extend(offers)
        y = (-np.array(x)[...,0]).tolist()
        commit = [q.sha([x[:j],y[:j],lot,event.get(str(j)),bank.get(str(j))])
                  for j,lot in enumerate(x)]
        tape = dict(x=x,y=y,events=event,bank=bank,commit=commit,locks={'16':{},'32':{}})
        case = q.Case(g,'invert','active',tape)
        chosen = case.pooled()
        self.assertEqual(chosen['index'],0)
        self.assertEqual(chosen['grade']['sign'],-1)
        self.assertEqual(chosen['grade']['complete'],128)
        forged = deepcopy(chosen)
        forged['graph']['sha'] = '0'*64
        with self.assertRaises(ValueError):
            q.same(forged,case.pooled(),'graph')
        for path in [('events','12','ranked',0,'entropy'),('x',20,0,0),('y',31,0),('commit',0)]:
            bad = deepcopy(tape)
            target = bad
            for item in path[:-1]:
                target = target[item]
            target[path[-1]] = 999
            with self.assertRaises(ValueError):
                q.Case(g,'invert','active',bad)


if __name__=='__main__':
    unittest.main()
