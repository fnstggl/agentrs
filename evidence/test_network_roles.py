from lab.network_roles import *
from lab.network_read import certificate_counts,verify
from lab.network_trial import source,buy
from lab.antichain import practice
import unittest

class Transport(unittest.TestCase):
    def test_certificates(self):
        h,n=ingest(practice_files())
        self.assertEqual(h,certificate_counts())
        self.assertEqual((sum(h.values()),n),(96,1883))

    def test_aliases(self):
        h=certificate_counts()
        a,b=(7,56)
        def swap(i):
            return (i&192)|((i&7)<<3)|((i&56)>>3)
        w=weight((a,b),h,'full')
        self.assertEqual(relation(75,(a,b)),relation(swap(75),(b,a)))
        for i,p in enumerate(w):self.assertEqual(p,w[swap(i)])

    def test_outside_support(self):
        cases,pre,*_=source(1)
        base=practice(lambda i:int(cases['keep'][i]))[0]
        h=certificate_counts()
        w=weight(base,h,'full')
        delta=cases['bypass']>cases['keep']
        x=min(np.flatnonzero(delta),key=lambda x:int(x).bit_count())
        self.assertNotIn(relation(int(x),base),h)
        self.assertGreater(w[x],0)

    def test_reader(self):
        data=json.loads(Path('roles_net/0.json').read_text())
        verify(data)
        data['jobs']['chain']['rows']['full'][11][1]^=1
        with self.assertRaises(AssertionError):verify(data)
