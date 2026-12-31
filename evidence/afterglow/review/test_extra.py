"""Negative fixtures for the supplemental reader."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import check_extra as C, check_extra_service as S
else:
    import check_extra as C, check_extra_service as S


class Diagnostics(unittest.TestCase):
    def test_interventions(self):
        x=np.asarray([[1023,31],[31,31]])
        for k,held in [('Fade',10),('Trail',5)]:
            s=C.W.world(791,k)[0]
            for op in ('history','sham'):
                wire,ids=C.intervention(s,op)
                self.assertEqual(len(ids),5)
                raw=C.execute(C.M.Machine(wire),s,x,op)
                self.assertEqual(raw[:,1].tolist(),[held if op=='sham' else 0,0])

    def test_no_copy(self):
        s=C.W.world(792,'Fade')[0]
        wire=bytes([1,2,2,1,3])
        dst=C.transfer(s,wire)
        self.assertEqual(dst[1][3][5:],[3,1,2,2,1])
        dst[1][3][5:]=s[1][3][5:]
        self.assertEqual(s,dst)
        for bad in (wire+b'x',b'12345',bytes([1,2,0,1,3])):
            with self.assertRaises(AssertionError):
                C.transfer(s,bad)

    def test_tape_mutation(self):
        row=C.read('late')[3]
        t=deepcopy(row['tapes']['replay'])
        g=row['g']+2000
        args=(C.schedules(row['g']-C.W.FIRST)['replay'],C.W.world(g,row['k']),g,16)
        C.tape(t,*args)
        t['y'][16][0]+=.01
        t['sha']=C.sha([t['x'],t['y']])
        with self.assertRaises(AssertionError):
            C.tape(t,*args)

    def test_grade_tamper(self):
        item=C.read('late')[4]
        g=item['g']+2000
        judge=C.Judge(C.W.world(g,item['k']),g,Counter())
        t=item['tapes']['opening']
        for target in ('head','prefix','raw','price'):
            a=deepcopy(item['opening'])
            if target=='head':
                a['score']['head'][0]+=.01
            if target=='prefix':
                a['score']['prefix']='0'*64
            if target=='raw':
                a['body']['raw']+=' '
                a['body']['sha']=C.sha(a['body']['raw'].encode())
            if target=='price':
                a['cumulative']['cpu']+=1.
            with self.assertRaises((AssertionError,ValueError)):
                judge.run(t,a,previous=[])

    def test_memory(self):
        bank=np.stack([S.P.array(C.W.world(i,'Fade')[0]) for i in range(5)])
        x=C.schedules(18)['opening']
        y=S.rows(bank,x)[2].reshape(-1,6)
        m=S.moments(bank,x[:8],y[:8])
        j,err,full=S.increment(m,bank,x,y,8)
        self.assertEqual(j,2)
        self.assertAlmostEqual(err,0.)
        wire=S.seal(bank,x,y.tolist(),full)
        w=dict(prior=S.EMPTY,memory=C.sha(wire),bytes=len(wire))
        S.verify_state(w,S.EMPTY,wire)
        with self.assertRaises(AssertionError):
            S.verify_state(w,S.EMPTY,wire+b'x')
        with self.assertRaises(AssertionError):
            S.verify_state(w,w['memory'],wire)
        m[0,1]+=1
        with self.assertRaises(AssertionError):
            S.increment(m,bank,x,y,8)


if __name__=='__main__':
    unittest.main()
