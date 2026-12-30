import unittest,json
from lab.separating import separation,agrees
from lab.separating_study import train,trial,Counter
from lab.workflow_forensics import difference
class TestSeparation(unittest.TestCase):
    def test_hidden_split(self):
        m=(((0,0,0,0),(0,0,0,0)),)
        v=(((1,0,0,0),(0,0,0,0)),((0,0,0,0),(0,0,1,0)))
        self.assertIsNone(separation(m,m))
        self.assertEqual(separation(m,v),(0,2))
        self.assertTrue(agrees(v,[[(0,0),(1,0)]],Counter()))
        self.assertFalse(agrees(v,[[(0,0),(2,0)]],Counter()))
    def test_fork(self):
        p,_=train(984)
        for k in ['branch','foreign','keep']:
            r=trial(984,87001,k,p['joint'],False)
            self.assertEqual(len(r['arms']),4)
            self.assertEqual(r['snapshot'],r['arms']['coverage']['events'][0]['before'])
