"""Planted defects in the post-hoc equipment audit."""
import json
import unittest
from pathlib import Path

if __package__:
    from . import extended as e
    from .test_reader import changed
else:
    import extended as e
    from test_reader import changed


class Edits(unittest.TestCase):
    def test_edits(self):
        x,source,prior = [json.loads(Path('inventory',f+'.jsonl').read_bytes().splitlines()[0])
                          for f in ('extended','rows','utility')]
        e.inspect(x,source,prior)
        for keys,value,reason in [
            (('kind',),'spend','order'),
            (('audit','pool'),None,'identity'),
            (('late','scores'),None,'commitment'),
            (('late','rejected'),-1,'commitment'),
            (('late','forecast'),0,'commitment'),
            (('trees','expanded'),None,'solver'),
            (('trees','fixed_utility'),None,'solver'),
            (('caps','16','outputs','cut',0),'','grades 16'),
            (('caps','16','outputs','restore',2),-1,'grades 16'),
            (('caps','32','outputs','expanded',1),[1,1],'grades 32'),
            (('caps','32','score','expanded32'),-1,'grades 32')]:
            with self.subTest(keys=keys),self.assertRaisesRegex(ValueError,reason):
                e.inspect(changed(x,keys,value),source,prior)
        with self.assertRaisesRegex(ValueError,'fixed medoid'):
            e.inspect(x,changed(source,('trees','medoid'),None),prior)


if __name__=='__main__':
    unittest.main()
