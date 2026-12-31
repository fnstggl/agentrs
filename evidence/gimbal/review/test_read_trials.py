"""Regression and corruption checks for saved intervention measurements."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import unittest
if __package__:
    from . import read_trials as R
else:
    import read_trials as R


class Readback(unittest.TestCase):
    def test_distinction(self):
        s=[2,[1,8]+[0]*10,[0]*12,[]]
        t=[3,s[1],[1]*12,[1]*12]
        w=R.shortest(s,t)
        self.assertEqual(w,[9,18,10])
        self.assertNotEqual(R.W.scalar(t,w)[-1],R.W.scalar(s,w)[-1])
        t[3][2]=0
        self.assertTrue(R.shortest(s,t))
        self.assertFalse(R.shortest(s,[3,s[1],s[2],[0]*12]))

    def test_sham(self):
        for k in ('Frame','Clutch'):
            s=R.W.world(432,k)[0]
            _,raw=R.edit(s,'sham')
            self.assertNotEqual(raw,R.M.lower(s))
            R.M.Machine(raw).proof(s)
            _,cut=R.edit(s,'cut')
            with self.assertRaises(ValueError):
                R.M.Machine(cut).proof(s)

    def test_disagreement(self):
        a=[0,1,1,-1,0,0,1]
        b=[-1,0,0,0,-1,1,-1]
        expected=sum(a[i]!=a[j] and b[i]==b[j] for i,j in combinations(range(len(a)),2))
        self.assertEqual(R.collisions(a,b),expected)

    def test_donor(self):
        start=[3,[1]*12,[0]*12,[0]*12]
        r=R.bind(start,(6,4),bytes([3,2,1,0]))
        self.assertEqual([i+1 for i,v in enumerate(r[2]) if v],[4,6])
        self.assertEqual([i+1 for i,v in enumerate(r[3]) if v],[6])
        self.assertEqual(start[2],[0]*12)
        for bad in (b'\x01',bytes([0,1,2,4]),bytes([0]*8)):
            with self.assertRaises(AssertionError):
                R.bind(start,R.SLOTS,bad)

    def test_receipt(self):
        r=R.data('late')[4]
        g=r['g']+2000
        world=R.W.world(g,r['k'])
        t=deepcopy(r['tapes']['repeat'])
        R.observations(t,g,world,16)
        t['y'][19][2]+=.01
        t['sha']=R.W.sha([t['x'],t['y']])
        with self.assertRaises(AssertionError):
            R.observations(t,g,world,16)
        a=deepcopy(r['arms']['beam'])
        t=r['tapes']['real']
        a['score']['head'][0]+=.1
        with self.assertRaises(ValueError):
            R.Judge(g,world,Counter()).release(t,a)
        a['work']['kept'][0][0]-=1
        with self.assertRaises(AssertionError):
            R.beam_meter(a['body']['s'],a['work'],t['x'],t['y'],Counter())


if __name__=='__main__':
    unittest.main()
