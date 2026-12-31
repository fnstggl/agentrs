"""Threshold, billing and delivery integrity checks on artificial data."""
import unittest
if __package__:
    from . import curve_read as c
else:
    import curve_read as c


class Prefix(unittest.TestCase):
    def test_horizon(self):
        early=c.line([.4,.95,.4,.5,.6,.7,.8],.99)
        last=c.line([.4]*6+[.95],.35)
        missing=c.line([.4]*7,.99)
        self.assertEqual((early['capped'],early['censored']),(10,False))
        self.assertEqual((last['capped'],last['censored']),(320,False))
        self.assertEqual((missing['capped'],missing['censored']),(320,True))
        self.assertEqual(early['primitive'],[.4]*5+[.95])
        report=c.summarize([early,last,missing])
        self.assertEqual(report['first_at_320'],1)
        self.assertEqual(report['censored'],1)
        self.assertEqual(report['reversal'],1)

    def test_work(self):
        tracker={}
        key=(0,'repeat')
        d=dict(cost=dict(cpu=2.,wall=3.,kib=99),work=dict(cpu=1.,wall=2.,kib=98))
        self.assertTrue(c.bill(d,tracker,key))
        with self.assertRaises(ValueError):
            c.bill(d,tracker,None)
        d['cost']['cpu']+=.01
        with self.assertRaises(ValueError):
            c.bill(d,tracker,key)

    def test_delivery(self):
        raw='irrelevant'
        head=[.5,.1]
        buf=c.s.canonical([raw,head])
        d=dict(artifact=dict(raw=raw,sha=c.s.sha(raw.encode())),head=head,
               delivery=c.s.sha(buf),wire=len(buf))
        c.display(d,dict(head=head))
        with self.assertRaises(ValueError):
            c.display(dict(d,wire=len(buf)+1),dict(head=head))


if __name__=='__main__':
    unittest.main()
