"""Small checks of state elimination, refitting, eligibility and role order."""
import unittest
import numpy as np
if __package__:
    from . import reserve_read as r,receive_read as q,reserve_diagnose as d
else:
    import reserve_read as r,receive_read as q,reserve_diagnose as d

ROWS=[[j for j in range(12) if j!=i][:3] for i in range(12)]
TRUE=[2,ROWS]
LITERAL=[0,[]]


class Diagnostics(unittest.TestCase):
    def test_filter(self):
        x=[0,4095,1]
        y=[4095,0,4095]
        model,cache,detail=r.decide(x,y,[LITERAL,TRUE,TRUE],'increment')
        self.assertEqual(detail['errors'],[1,0,0])
        self.assertEqual(model,TRUE)
        self.assertEqual(cache,[TRUE,TRUE])
        self.assertEqual(detail['action'],'survive')
        self.assertEqual(detail['memory'],r.sha(cache))
        frozen,_,w=r.decide(x,y,[LITERAL],'frozen')
        self.assertEqual(frozen,LITERAL)
        self.assertEqual(w['minimum'],1)
        _,_,w=r.decide(x,x,[TRUE],'cache')
        self.assertEqual(w['action'],'rebuild')
        self.assertEqual(w['size'],1)

    def test_wire(self):
        rows=[[z,y,x] for x,y,z in ROWS]
        first=q.material([1,rows])
        delayed=q.material([3,rows])
        self.assertEqual(first,bytes([1,2,3,0,2,3]))
        self.assertEqual(delayed,bytes([3,1,2,3,0,2]))
        self.assertEqual(d.match('Lag',delayed,rows),2)
        self.assertEqual(d.match('Lag',first,rows),0)
        self.assertEqual(d.match('Relay',first,rows),2)
        self.assertEqual(q.distract(bytes([0,1,2,7,11,9])),bytes([0,1,3,8,2,10]))
        after=q.inject(delayed,[LITERAL,TRUE])
        self.assertEqual(after[0],LITERAL)
        self.assertEqual(after[1][1][5],[8,6,7])
        self.assertEqual(after[1][1][6],[8,5,7])
        with self.assertRaisesRegex(ValueError,'slots'):
            q.inject(bytes(6),[TRUE])

    def test_adverse_grade(self):
        # Calibrate using a true tie at one half, the zero orientation wins.
        self.assertEqual(r.w.head(np.array([0,4095]),[0,0]),(0,[12,12]))
        trial=r.Auditor(1001,LITERAL,0)
        body=r.vm.lower(LITERAL)
        meter={'cpu':0.01,'kib':2048,'wall':0.01}
        report={'fee':meter,'execution':meter,'q':1}
        with self.assertRaisesRegex(ValueError,'charge or grade'):
            trial.score(body,[0,4095],[0,4095],report,meter)
        body['raw']=body['raw']+' '
        with self.assertRaisesRegex(ValueError,'graph bytes'):
            trial.score(body,[0,4095],[0,4095],report,meter)


if __name__=='__main__':
    unittest.main()
