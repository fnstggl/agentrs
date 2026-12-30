"""Pilot corruption checks. Run from evidence/."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

if __package__:
    from . import reader as r
else:
    import reader as r


def changed(row,keys,value):
    result = deepcopy(row)
    node = result
    for k in keys[:-1]:
        node = node[k]
    node[keys[-1]] = value
    return result


class Damage(unittest.TestCase):
    def test_rows(self):
        data = list(map(json.loads,Path('inventory/screen.jsonl').read_bytes().splitlines()))
        for bad in (data[:-1],data+[data[0]],data[::-1]):
            with self.assertRaisesRegex(ValueError,'membership'):
                r.screen(bad)
        x = data[2]
        r.inspect(x)
        for keys,value,reason in [
           (('price',),447,'budget'),
           (('forecast',0,0),[0,0,0],'action'),
           (('forecast',2,1),[1,1,1],'forecast'),
           (('forecast',5,2),'','prefix'),
           (('rows',31,1),[2,1],'receipt'),
           (('gold',),-1,'judge'),
           (('trees','joint16'),None,'model'),
           (('support','joint32'),None,'support'),
           (('results','16','fit','first',0),'','grade 16'),
           (('results','32','fit','joint16',1),[1,1],'grade 32'),
           (('results','32','fit','independent32',2),-1,'grade 32'),
           (('results','32','majority'),999,'grade 32')]:
            with self.subTest(keys=keys),self.assertRaisesRegex(ValueError,reason):
                r.inspect(changed(x,keys,value))


if __name__=='__main__':
    unittest.main()
