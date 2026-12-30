"""Post-hoc development audit, representative record and planted defects."""
import json
import unittest
from pathlib import Path

if __package__:
    from . import follow_check as f
    from .test_live_check import changed
else:
    import follow_check as f
    from test_live_check import changed


class Follow(unittest.TestCase):
    def test_damage(self):
        def first(k):
            return json.loads(Path('interlock',k+'.jsonl').read_bytes().splitlines()[0])
        row,p,prior = map(first,('rows','priors','training'))
        case,other = map(json.loads,Path('interlock/follow.jsonl').read_bytes().splitlines()[:2])
        mass = f.marginals(p)
        data,units = f.acquire(row,case['ask'],mass)
        f.acquire(row,case['ask'],mass,True)
        f.controls(row,case['ask'],data,prior,mass,units)
        f.rerank(row,case['rank'],mass)
        f.transfer(row,other,case,'ask')
        with self.assertRaisesRegex(ValueError,'marginal prior'):
            f.marginals(changed(p,('mass',2,1),0))
        stages = dict(rank=lambda q:f.rerank(row,q['rank'],mass),
                      trace=lambda q:f.acquire(row,q['ask'],mass),
                      buyer=lambda q:f.acquire(row,q['ask'],mass,True),
                      fit=lambda q:f.controls(row,q['ask'],data,prior,mass,units),
                      reuse=lambda q:f.transfer(row,other,q,'ask'))
        for stage,keys,value,why in [
          ('rank',('rank','16','score','contact'),0,'rank 16'),
          ('rank',('rank','32','trees','learned'),None,'rank 32'),
          ('trace',('ask','pre',2,1),-2,'commitment 10'),
          ('trace',('ask','identity'),None,'identity'),
          ('trace',('ask','labels',31),2,'receipts'),
          ('buyer',('ask','other_choices',1),None,'information tape'),
          ('fit',('ask','caps','16','score','cut'),-1,'caps 16'),
          ('fit',('ask','caps','32','vm',2),-1,'caps 32'),
          ('fit',('ask','programs','best'),None,'controls'),
          ('fit',('ask','cost','first'),0,'work'),
          ('reuse',('ask','reuse','tokens','intact'),None,'donation'),
          ('reuse',('ask','reuse','outputs','restore',2),-1,'donation')]:
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError,why):
                stages[stage](changed(case,keys,value))


if __name__=='__main__':
    unittest.main()
