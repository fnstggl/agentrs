"""Integer threshold, insertion order and corruption checks."""
import unittest
import numpy as np
if __package__:
    from .read_service import advance,permit,request
    from .read_world import D01,binary,sha
else:
    from read_service import advance,permit,request
    from read_world import D01,binary,sha


class Service(unittest.TestCase):
    def test_limits(self):
        for n in (16,20,24,32):
            i=int(.36*n)
            self.assertTrue(permit(i,n))
            self.assertFalse(permit(i+1,n))

    def test_reuse(self):
        x=[[0]*4]*20
        y=[[1]*4]*20
        bank=np.array([[v]+[0]*17 for v in (4,8,12)],'i4')
        state,s,w=request('increment',x[:16],y[:16],b'',D01,D01,bank,{})
        self.assertEqual(w['reason'],'start')
        seen,raw,loss=advance(state,x,y)
        self.assertEqual(seen[:,0].tolist(),[8,4,12])
        self.assertEqual(raw.tolist(),[80]*3)
        self.assertEqual(loss.tolist(),[0]*3)
        _,s,w=request('increment',x,y,state,D01,D01,bank,{})
        self.assertEqual((w['reason'],w['choice'],s),('reuse',0,D01))
        y[-2:]=[[0]*4]*2
        _,s,w=request('increment',x,y,state,D01,D01,bank,{})
        self.assertEqual(w['reason'],'rebuild')
        y[1]=[0]*4
        with self.assertRaises(ValueError):
            advance(state,x,y)

    def test_wrong_raw(self):
        x=[[0]*4]*20
        v=dict(n=16,prefix=sha([x[:16],x[:16]]),bank=[[8]+[0]*17],raw=[1])
        with self.assertRaises(ValueError):
            advance(binary(v),x,x)


if __name__=='__main__':
    unittest.main()
