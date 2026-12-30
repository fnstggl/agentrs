"""Mutation checks. Alter copies in memory only, from evidence/."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
if __package__:
    from .doc_check import validate, membership
else:
    from doc_check import validate, membership


class Tamper(unittest.TestCase):
    def test_reject(self):
        rows = list(map(json.loads,Path('work/panel.jsonl').read_bytes().splitlines()))
        membership(rows)
        for altered in [rows[1:], rows+[rows[-1]], [rows[1],rows[0]]+rows[2:]]:
            with self.assertRaisesRegex(ValueError,'membership'):
                membership(altered)
        validate(rows[0])
        for path,value,why in [
            (('code',),'outdated','manifest'),
            (('tape',0),[1,1,0],'public event'),
            (('tape',0),[0,0],'repeat'),
            (('tape',0,1),1-rows[0]['tape'][0][1],'reply'),
            (('forecast',0),2.,'forecast'),
            (('replay_sha',),'unrelated','replay'),
            (('freeze',),1,'freeze'),
            (('units',),396,'charges'),
            (('deployment','32','graph'),'old','program hash'),
            (('deployment','16','head'),[0,0],'refit'),
            (('deployment','16','bits'),-1,'runtime output'),
            (('interventions','cut'),rows[0]['interventions']['sham'],'program hash'),
            (('interventions',),{},'missing control'),
            (('work','rejected'),0,'class work'),
            (('scores','reopen'),[0,0],'scores'),
            (('provenance','chosen'),False,'selection')
        ]:
            with self.subTest(path=path):
                altered=deepcopy(rows[0])
                parent=altered
                for key in path[:-1]:
                    parent=parent[key]
                parent[path[-1]]=value
                with self.assertRaisesRegex(ValueError,why):
                    validate(altered)


if __name__=='__main__':
    unittest.main()
