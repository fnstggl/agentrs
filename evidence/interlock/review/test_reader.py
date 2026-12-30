"""Planted corruptions in a pilot record. Run from evidence/."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

if __package__:
    from .reader import inspect, pilot
else:
    from reader import inspect, pilot


class Tamper(unittest.TestCase):
    def test_reject(self):
        rows = list(map(json.loads,Path('interlock/pilot.jsonl').read_bytes().splitlines()))
        for changed in (rows[:-1],rows+[rows[0]],[rows[1],rows[0]]+rows[2:]):
            with self.assertRaisesRegex(ValueError,'membership'):
                pilot(changed)
        inspect(rows[1])
        for keys, value, why in [
            (['trace',0,0],31,'action'),
            (['trace',1,1],.125,'forecast'),
            (['trace',2,2],1-rows[1]['trace'][2][2],'reply'),
            (['16','fixed'],0,'cap scores'),
            (['32','fresh'],1,'cap scores'),
            (['32','pool'],0,'cap scores'),
            (['candidate_words'],0,'candidate work'),
            (['cost'],321,'budget')
        ]:
            with self.subTest(keys=keys):
                altered=deepcopy(rows[1])
                obj=altered
                for k in keys[:-1]:
                    obj=obj[k]
                obj[keys[-1]]=value
                with self.assertRaisesRegex(ValueError,why):
                    inspect(altered)


if __name__ == '__main__':
    unittest.main()
