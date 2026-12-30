"""Rheology screen tests. Run with the default pilot archive from evidence/."""
from copy import deepcopy
import json
import unittest

if __package__:
    from . import reader as r
else:
    import reader as r


def altered(row,keys,value):
    result = deepcopy(row)
    target = result
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    return result


class Corrupt(unittest.TestCase):
    def test_pilot(self):
        raw = r.decode().splitlines()
        for data in (raw[:-1],raw+[raw[0]],raw[::-1]):
            with self.assertRaisesRegex(ValueError,'membership'):
                r.verify(b'\n'.join(data))
        first = json.loads(raw[1])
        r.inspect(first)
        for keys,value,error in [
           (('history',0,'mode'),'snap','event schema'),
           (('history',2,'choice'),-1,'action 2'),
           (('history',5,'value'),-1,'forecast 5'),
           (('history',6,'candidate'),[],'candidate 6'),
           (('history',0,'cost'),0,'action 0'),
           (('paid',0,0,0,1),4,'paid words'),
           (('paid',31,1),1001,'paid words'),
           (('charge',),0,'bill'),
           (('tested',),0,'bill'),
           (('specs','nnls'),[],'fit nnls'),
           (('caps','16','outputs','random',0),'','deployment'),
           (('caps','32','outputs','nnls',1),-1e6,'deployment'),
           (('caps','32','outputs','ridge32',3,0),-1,'deployment'),
           (('caps','32','score','library'),-1,'endpoint'),
           (('caps','32','mae','omp32'),-1,'endpoint')]:
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError,error):
                r.inspect(altered(first,keys,value))


if __name__=='__main__':
    unittest.main()
