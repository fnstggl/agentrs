"""Synthetic service replay controls, including cap persistence."""
from collections import Counter
import unittest
if __package__:
    from . import service_check as r
else:
    import service_check as r

A=[[2,1,3,1],[4,1,5,1],[6,1,7,1]]
L=['latch',A,A]
X=[[453],[449],[448,897],[450,897],[452,901],[456,905],[462,911],[448,901]]
Y=[1,1,0,0,1,1,1,0]
Q=((452,901),)*32


class TestService(unittest.TestCase):
    def test_promote(self):
        old=(4,[r.LINEAR,L],0)
        record,state=r.decide('keep',([r.LINEAR],{}),X,Y,Q,old)
        self.assertEqual(record['choices'],[L])
        self.assertEqual((record['retained'],record['cached']),(True,False))
        self.assertEqual(record['fit_rows'],8)
        self.assertEqual(record['compatibility'],5)
        self.assertEqual(record['answers'],[1]*32)
        self.assertEqual(state,(8,[L],0))

    def test_program_cache(self):
        old=(4,[L],0)
        a,_=r.decide('cache',([r.LINEAR],{}),X,Y,Q,old)
        b,_=r.decide('fresh',([L],{}),X,Y,Q,old)
        self.assertTrue(a['retained'] and a['cached'])
        self.assertTrue(b['cached'] and not b['retained'])
        self.assertEqual((a['fit_rows'],b['fit_rows']),(4,4))
        with self.assertRaises(ValueError):
            r.decide('cache',([L],{}),X,Y,Q,(4,[L],1))

    def test_rank(self):
        draws=[(0,0,1),(1,0,2),(0,0,1),(1,1,0),(0,2,0)]
        self.assertEqual(r.take(draws,range(len(draws)),True),[0,3,4,1])
        self.assertEqual(r.take(draws,range(len(draws)),False),[0,1,3,4])

    def test_threshold(self):
        cap=1<<20
        self.assertFalse(r.censor(False,4.,cap,cap))
        for sample in ((4.000001,cap,cap),(4.,cap+1,cap),(4.,cap,cap+1)):
            self.assertTrue(r.censor(False,*sample))
        self.assertTrue(r.censor(True,.1,100,100))

    def test_censor_and_state_size(self):
        prior=(0,[],0)
        stream={}
        for n in (4,8):
            item,prior=r.decide('fresh',([L],{}),X[:n],Y[:n],Q,prior)
            stream[str(n)]={'cpu':4.1+n*.01,'wall':5.,'peak':1000,
                            'raw':32,'hits':0,'failed':True,'result':item}
        args=('fresh',{n:{'fresh':([L],{})} for n in (4,8)},X,Y,
              {4:Q,8:Q},{4:[1]*32,8:[1]*32},stream,{'4':Counter(),'8':Counter()})
        r.audit_stream(*args)
        stream['8']['result']['state_bytes']-=1
        with self.assertRaises(ValueError):
            r.audit_stream(*args)


if __name__=='__main__':
    unittest.main()
