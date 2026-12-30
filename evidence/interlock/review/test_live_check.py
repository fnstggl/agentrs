"""Mutation checks for development evidence. Run from evidence/."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

if __package__:
    from . import live_check as c
else:
    import live_check as c


def changed(row,keys,value):
    altered = deepcopy(row)
    leaf = altered
    for k in keys[:-1]:
        leaf = leaf[k]
    leaf[keys[-1]] = value
    return altered


class Tamper(unittest.TestCase):
    def test_valid_and_broken(self):
        rows = [json.loads(l) for l in Path('interlock/rows.jsonl').read_bytes().splitlines()]
        priors = {p['history']:p for p in map(json.loads,Path('interlock/training.jsonl').read_bytes().splitlines())}
        x,y = rows[:2]
        p = priors[x['group']]
        c.member(rows,priors)
        data = c.live(x,p)
        c.controls(x,p,data)
        c.donation(x,y)
        for bad in [rows[:-1],rows+[x],[y,x]+rows[2:],[x,x]+rows[2:]]:
            with self.assertRaisesRegex(ValueError,'membership'):
                c.member(bad,priors)
        stages = dict(checks=lambda q:c.member([q]+rows[1:],priors),trace=lambda q:c.live(q,p),
                      frozen=lambda q:c.controls(q,p,data),donate=lambda q:c.donation(q,y))
        for method,keys,value,reason in [
            ('checks',['prior'],'','manifest'),
            ('checks',['signature'],'','manifest'),
            ('checks',['tape'],y['tape']+1,'tape'),
            ('checks',['own'],{},'controls'),
            ('trace',['commitments',4],'','commitment 12'),
            ('trace',['states','32','state'],'','state 32'),
            ('trace',['choices',0],-1,'choices'),
            ('trace',['replies',31],2,'paid'),
            ('trace',['charge'],640,'paid'),
            ('trace',['identity'],'','replay'),
            ('frozen',['work','pooled'],0,'work'),
            ('frozen',['trees','best'],x['trees']['live'],'tree best'),
            ('frozen',['caps','32','outputs','live',0],'','grade 32'),
            ('frozen',['caps','32','outputs','live',1],[1,1],'grade 32'),
            ('frozen',['caps','16','outputs','cut'],x['caps']['16']['outputs']['sham'],'grade 16'),
            ('frozen',['caps','32','score','best32'],999,'grade 32'),
            ('donate',['transfer','tokens','intact'],x['trees']['live'],'donation'),
            ('donate',['transfer','outputs','restore',2],-1,'donation'),
            ('donate',['transfer','work','empty'],0,'donation')]:
            with self.subTest(keys=keys),self.assertRaisesRegex(ValueError,reason):
                stages[method](changed(x,keys,value))


if __name__=='__main__':
    unittest.main()
