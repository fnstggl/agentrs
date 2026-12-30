"""Damage to the archived late-response experiment must fail reconstruction."""
from copy import deepcopy
import json
import sys
import unittest

if __package__:
    from . import late_check as v
else:
    import late_check as v


def altered(row,keys,value):
    result = deepcopy(row)
    leaf = result
    for k in keys[:-1]:
        leaf = leaf[k]
    leaf[keys[-1]] = value
    return result


class Evidence(unittest.TestCase):
    def test_tamper(self):
        rows = list(map(json.loads,v.archive().splitlines()))
        with self.assertRaisesRegex(ValueError,'membership'):
            v.checks(rows[:-1])
        q = rows[0]
        net = v.model(q['group'],PUBLIC)
        v.inspect(q,net)
        for path,value,why in [
                (('first',),1,'receipts'),
                (('charge',),0,'receipts'),
                (('paid',31,1),-1,'receipts'),
                (('bills','mutate32','input'),q['bills']['conditional32']['input'],'selection prefix'),
                (('bills','mutate32','posterior'),'','posterior'),
                (('bills','suppress32','words'),0,'allowance'),
                (('specs','conditional32'),q['specs']['conditional'],'selected'),
                (('caps','16','outputs','conditional',0),'','output'),
                (('caps','32','outputs','conditional',3,0),-2,'output'),
                (('caps','32','outputs','mutate32',1),-1e8,'output'),
                (('caps','32','score','mutate32'),999,'endpoint')]:
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,why):
                v.inspect(altered(q,path,value),net)


PUBLIC = '--public' in sys.argv
if __name__=='__main__':
    unittest.main(argv=sys.argv[:1])
