import unittest
from lab.fieldgate import practice,run,world
from lab.retain import BATCH

class TestGate(unittest.TestCase):
    def test_training_and_restart(self):
        params,_,_=practice(102,6)
        a=run(312,'compound',params)
        self.assertEqual(a['work']['live']['attempted'],10*BATCH)
        self.assertEqual(a['work']['restart']['attempted'],10*BATCH)
        self.assertEqual(a['work']['live']['traversals'],a['work']['live']['fits']*96+a['work']['live']['forecasts']*6)
        self.assertEqual(a['work']['live']['attempted'],a['work']['live']['rejected']+a['work']['live']['accepted'])
        self.assertEqual(a['live']['q16'],a['restore']['q16'])
        self.assertEqual(a['live']['q32'],a['restore']['q32'])
        self.assertEqual(len(a['live']['hash']),64)
        self.assertIn('path',a)
        self.assertEqual(a['path'],run(312,'compound',params)['path'])

    def test_same_base(self):
        self.assertEqual(world(110,'keep')[0],world(110,'relabel')[0])
        self.assertNotEqual(world(110,'relabel')[2],world(111,'relabel')[2])
