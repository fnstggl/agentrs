"""Fault injection on one development recipient, including all original controls."""
import json
from pathlib import Path
import unittest

if __package__:
    from . import development as d
    from .test_reader import changed
else:
    import development as d
    from test_reader import changed


class BadTrace(unittest.TestCase):
    def test_corruption(self):
        first = json.loads(Path('inventory/rows.jsonl').read_bytes().splitlines()[0])
        weights = d.read_training()[20]
        d.inspect(first,weights)
        for keys,value,reason in [
           (('charge',),0,'budget'),
           (('pre',0,0),[4,255,1],'action'),
           (('pre',1,2),None,'proposal 9'),
           (('pre',11,3),'','commitment 19'),
           (('rows',21,1),[1,2],'receipt'),
           (('original',),'','identity'),
           (('slots','16',0,0),2,'activations'),
           (('trees','solo'),None,'control solo'),
           (('trees','pooled32'),None,'control pooled32'),
           (('trees','strong'),None,'control strong'),
           (('caps','16','outputs','cut',2),-1,'artifact'),
           (('caps','16','outputs','restore',0),'','artifact'),
           (('caps','32','outputs','live',1),[1,1],'artifact'),
           (('caps','32','score','revision'),129,'grade'),
           (('other','blind','charge'),0,'budget')]:
            with self.subTest(keys=keys),self.assertRaisesRegex(ValueError,reason):
                d.inspect(changed(first,keys,value),weights)


if __name__=='__main__':
    unittest.main()
