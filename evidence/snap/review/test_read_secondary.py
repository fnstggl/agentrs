"""Tamper tests using copies of public supplementary receipts."""
import copy
import unittest
from snap.review import read_world as W
if __package__:
    from . import read_secondary as R
else:
    import read_secondary as R


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec=W.archive(W.HERE,'reuse')[4]
        cls.row=W.archive(W.HERE,'late')[4]

    def test_packet(self):
        s=[0,0,[[0,0],[19,1]]]
        arm=dict(work={'packet':'f000'},body={'s':[0,16,s[2]]})
        R.bind(arm,16,s)
        for value in ('f00000','', '0000','f001'):
            with self.assertRaises(ValueError):
                R.bind(dict(arm,work=dict(packet=value)),16,s)
        with self.assertRaises(ValueError):
            R.bind(dict(arm,body={'s':s}),16,s)

    def test_grade_and_byte_changes(self):
        r=R.Reader()
        r.world(self.rec['g'],self.rec['k'],1000)
        t=self.rec['tape']
        a=self.rec['arms']['intact']
        r.check('intact',t,a)
        for key in ('hits','head','prefix','features','artifact'):
            b=copy.deepcopy(a)
            b['score'][key]=None
            with self.assertRaises(ValueError):
                r.check('intact',t,b)
        for key in ('raw','bytes','charge'):
            b=copy.deepcopy(a)
            b['body'][key]=None
            with self.assertRaises(ValueError):
                r.check('intact',t,b)

    def test_duplicate_evidence(self):
        t=self.row['tapes']
        u=copy.deepcopy(t['repeat'])
        g,k=self.row['g'],self.row['k']
        R.purchase(u,g,k,'repeat',t['start'])
        u['moves']*=2
        with self.assertRaises(ValueError):
            R.purchase(u,g,k,'repeat',t['start'])
        u=copy.deepcopy(t['real'])
        u['y'][25][3]^=1
        u['sha']=W.sha([u['x'],u['y']])
        with self.assertRaises(ValueError):
            R.purchase(u,g,k,'real',t['truncate'])

    def test_trace(self):
        s=self.rec['arms']['absent']['body']['s']
        w=copy.deepcopy(self.rec['work'])
        R.proposal(self.rec['tape'],w['model'],w,s,0)
        w['trace']['colors']+=128
        with self.assertRaises(ValueError):
            R.proposal(self.rec['tape'],w['model'],w,s,0)

    def test_separator(self):
        a=[0,0,[[0,0],[4,1]]]
        b=[0,16,a[2]]
        self.assertEqual(R.witness(a,a),[])
        self.assertEqual(R.witness(a,b),[3])
        self.assertEqual(R.packet(0),'0000')
        self.assertEqual(R.packet(16),'f000')


if __name__=='__main__':
    unittest.main()
