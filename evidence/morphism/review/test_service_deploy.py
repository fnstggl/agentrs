"""Faults and limit edges for the service receipt reader."""
from collections import Counter
from copy import deepcopy
import unittest

if __package__:
    from . import service_deploy as s
else:
    import service_deploy as s


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel,cls.active,cls.record = [s.p.archive(stem)[0][0] for stem in
                                         ('panel-0','probe-0-active','service-0')]
        cls.base,truth = s.p.tapes(cls.panel)
        paid = s.p.evidence(cls.panel,cls.active,cls.base,truth)
        cls.request = s.stream(cls.panel,paid,truth)[16]
        s.verify(cls.panel,cls.active,cls.record,{},Counter())

    def test_boundaries(self):
        item = self.record['runs']['multi']['result']['carry']['outputs'][2].copy()
        item.update(cpu=2_000_000_000,steps=10_000_000,stored=1_000_000,miss=False)
        item['correct'] = sum(a==b for a,b in zip(item['answers'],self.request[2],strict=True))
        def deliver(obj):
            s.delivery(obj,self.request,{},None,len(self.base['graph']))
        deliver(item)
        for metric in ('cpu','steps','stored'):
            trial = item.copy()
            trial[metric] += 1
            with self.assertRaisesRegex(ValueError,'cap'):
                deliver(trial)
            trial.update(miss=True,correct=0)
            deliver(trial)
            trial.update(correct=1)
            with self.assertRaisesRegex(ValueError,'accuracy'):
                deliver(trial)

    def test_mutations(self):
        for method,reason,alter in [
            ('carry','request digest',lambda x:x.update(paid='0'*64)),
            ('carry','execution',lambda x:x['answers'].__setitem__(0,(x['answers'][0]+1)%4)),
            ('carry','expected VM',lambda x:x.update(vm='0'*64)),
            ('carry','vote receipt',lambda x:x['work'][-1].__setitem__(2,x['work'][-1][2]+1)),
            ('carry','retained memory',lambda x:x.update(stored=x['stored']+1)),
            ('memo','edit schedule',lambda x:x['work'].pop(0)),
            ('erase','editor steps',lambda x:x.update(steps=x['steps']+1)),
            ('cold','accuracy',lambda x:x.update(correct=-1)),
            ('greedy','serialization',lambda x:x.update(bytes=x['bytes']+1)),
            ('witness','witness storage',lambda x:x.update(stored=x['stored']+1)),
            ('witness','witness budget',lambda x:x['work'][0].update(expanded=15001)),
            ('public','screen advances',lambda x:x.update(steps=0)),
            ('public','public bank',lambda x:x.update(stored=x['stored']+1))
        ]:
            with self.subTest(reason=reason):
                trial = deepcopy(self.record)
                alter(trial['runs']['multi']['result'][method]['outputs'][2])
                with self.assertRaisesRegex(ValueError,reason):
                    s.verify(self.panel,self.active,trial,{},Counter())


if __name__=='__main__':
    unittest.main()
