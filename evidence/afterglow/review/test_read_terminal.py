"""Synthetic schedules for the retained program reader."""
import unittest
import numpy as np
if __package__:
    from .read_terminal import recover,nominate,unique,inputs,P
    from .read_last_reach import scores
    from .read_world import world,signal,OPEN
else:
    from read_terminal import recover,nominate,unique,inputs,P
    from read_last_reach import scores
    from read_world import world,signal,OPEN


class Retention(unittest.TestCase):
    def test_snapshot_tick(self):
        s=world(88,'Trail')[0]
        moves,recipes=P.construction(s)
        events=np.zeros((12,1600),dtype='i4')
        idx=4
        events[:,199]=(idx<<4)+9
        events[:,200]=(idx<<4)+8
        expect=recipes[1+2*len(moves)+idx]
        endpoint=np.tile(expect,(12,1))
        wins=np.full(12,200)
        rows=recover(recipes[0],moves,events,wins,endpoint)
        self.assertTrue(np.array_equal(rows,np.tile(expect,(96,1))))
        with self.assertRaises(ValueError):
            recover(recipes[0],moves,events,wins-1,endpoint)

    def test_ties(self):
        s=world(134,'Fade')[0]
        x=OPEN+P.synthetic(16)
        y=signal(s,x)[0]
        bank=np.tile(P.array(s),(109,1))
        mask=unique(bank)
        self.assertEqual(mask.sum(),1)
        model={j:np.zeros((90,2))for j in (0,1,10,100)}
        q=inputs(bank,x,y,mask)
        result=nominate(q,model,mask)
        self.assertEqual(result.pop('stable'),108)
        self.assertEqual(set(result.values()),{0})
        self.assertTrue((q[0]==0).all())

    def test_control_margin(self):
        m=np.zeros((109,90))
        risk=np.ones((3,109))
        keep=np.zeros(109,dtype=bool)
        keep[0]=keep[4]=True
        m[3,0]=20
        m[4,0]=4
        energy=np.zeros(109)
        coeff=np.zeros((90,2))
        coeff[0]=1
        models={j:coeff for j in (1,10,100)}
        models[0]=np.zeros((90,2))
        energy[-1]=1.01e-7
        r=nominate((m,None,risk,energy),models,keep)
        self.assertEqual((r['learning'],r['stable'],r['medoid'],r['zero']),(4,0,0,0))

    def test_envelope(self):
        z=np.asarray([[0,1,3],[0,1,3],[0,0,0]])
        test=np.array([[1,1],[1,2],[0,0]])
        points,heads=scores(z,[1.,2.,4.],test,np.array([2.,3.]))
        self.assertEqual(int(points.argmax()),1)
        self.assertEqual(points[1],1.)
        self.assertEqual(heads[2,0],0.)


if __name__=='__main__':
    unittest.main()
