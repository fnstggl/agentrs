"""Simple delayed evidence and display checks, with no data files."""
import unittest
import numpy as np
if __package__:
    from .read_late import view,first,binning
else:
    from read_late import view,first,binning


class Late(unittest.TestCase):
    def test_indices(self):
        t={'x':list(range(32)),'y':[i%7 for i in range(32)],'ok':True}
        for key,expected in (('repeat',list(range(16))*2),('early',list(range(16))),
                             ('empty',list(range(16))+[0]*16),
                             ('suppress',list(range(24))+[0]*8),('audit',t['x'])):
            z=view(t,key)
            self.assertEqual(z['x'],expected)
            self.assertEqual(z['y'],[i%7 for i in expected])
        self.assertEqual(t['x'],list(range(32)))
        with self.assertRaises(ValueError): view(t,'other')

    def test_thresholds(self):
        t={'x':list(range(32)),'y':[1]*32}
        z=np.full(32,4)
        self.assertEqual(binning(first(t,z,4)),'none')
        for n,b in [(1,'early'),(16,'early'),(17,'middle'),(24,'middle'),
                    (25,'last'),(32,'last')]:
            v=z.copy()
            v[n-1:]=3
            q=first(t,v,4)
            self.assertEqual(q,dict(order=n,word=n-1,forecast=0,actual=1))
            self.assertEqual(binning(q),b)
        self.assertEqual(first(t,z,3)['order'],1)


if __name__=='__main__':
    unittest.main()
