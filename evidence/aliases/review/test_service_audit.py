"""Corruption tests using only a published service case."""
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import service_audit as s
else:
    import service_audit as s


class TestReceipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape,cls.record=[s.p.read(Path('aliases'),stage,'delayed')[0]
                             for stage in ('tapes','service')]
        graph=s.build('Keep').dump().encode()
        cls.items={z['n']:(0,0,[],(0,b''),graph,z['result']) for z in cls.record['grades']}

    def replay(self,record):
        return s.check_run(record,self.tape,self.items,'repeated','retain')

    def test_static(self):
        v=self.replay(self.record)
        self.assertEqual((v['stats']['stored_hits'],v['stats']['writer_calls']),(3,0))
        self.assertAlmostEqual(v['common']+v['exclusive'],v['total'])

    def test_corruption(self):
        for field,change in (('cpu',1.),('writer_calls',1),('hit',False),('head',1),('stored',0),
                             ('added',8),('program','bad'),('paid','1')):
            record=deepcopy(self.record)
            deadline=record['records']['repeated']['retain']['deadlines'][1]
            self.assertNotEqual(deadline[field],change)
            deadline[field]=change
            with self.assertRaises(ValueError):
                self.replay(record)

    def test_limits(self):
        for key in ('cpu','kib'):
            record=deepcopy(self.record)
            deadline=record['records']['repeated']['retain']['deadlines'][1]
            if key=='cpu':
                deadline['cost']['cpu']+=11.
                deadline['cpu']+=11.
            else:
                deadline['cost']['kib']=4194305
            with self.assertRaises(ValueError):
                self.replay(record)


if __name__=='__main__':
    unittest.main()
