"""Synthetic checks only. No project device or development labels."""
import json
import unittest
import numpy as np
from survey import host,port
from lab import traverse

if __package__:
    from . import survey_math as a
else:
    import survey_math as a


class Travel(unittest.TestCase):
    def test_protocol(self):
        call=host.device(('flat',None,-1))
        for n in range(32):
            w=a.OPENING[n].copy() if n<2 else [n*12]+[n%4]*12
            a.word(w,12,n)
            self.assertEqual(a.fees(n+1),port.prices(n+1))
            for wrong in ([576]+12*[0],[-1]+12*[0],[0]+[4]+[0]*11,[2]+[4]*12,
                          [False]+[2]*12,[0]+11*[2],[0]+12*[True],a.OPENING[(n+1)%2]):
                with self.assertRaises(ValueError):
                    a.word(wrong,12,n)
                with self.assertRaises(ValueError):
                    call(wrong)
            self.assertEqual(call(w),[-1]*12)
        with self.assertRaises(ValueError):
            call([40]+12*[0])

    def test_seeds(self):
        for g in (89113702,89113801,89113903):
            self.assertEqual(a.fresh(g),host.goals(g))
            for mode in a.INSTALL:
                spec,s=a.source(g,mode)
                name,f,sgn=host.install(g,mode)
                self.assertEqual((spec['kind'],s),(name,sgn))
                if name in a.COMPARE:
                    self.assertEqual(spec['field'],f.ravel().tolist())
                if name=='key':
                    self.assertEqual(spec['direction'],f)

    def test_joint(self):
        # Crossing and reversal, then three steps along a straight segment.
        surface=[0]*576
        surface[23]=1
        w=[0,2,0,0,0,0]+[1]*7
        for law,start in [('lag',[2,1,2,1,1]),('run',[2,2,2,2,2])]:
            m=dict(kind=law,field=surface)
            self.assertEqual(a.predict(m,[w])[0,:5].tolist(),start)
            self.assertTrue(np.all(a.predict(m,a.OPENING)==1))
            self.assertTrue(np.array_equal(a.predict(m,[w]),
                 a.predict(dict(kind=law,field=[1-v for v in surface]),[w])))

    def test_graphs(self):
        self.assertEqual(a.STEPS,traverse.STEP)
        # Include every possible active first move from every site on a
        # nonconstant field, and paths that exercise both wrap directions.
        rng=np.random.default_rng(917232)
        x=a.OPENING+[[p]+[q,(q+2)%4]+rng.integers(4,size=10).tolist()
                     for p in range(576) for q in range(4)]
        g=a.fresh(91170037)
        field=rng.integers(2,size=576).tolist()
        specs=[dict(kind='flat')]+[dict(kind='key',direction=v) for v in range(4)]
        specs.extend(dict(kind=k,field=field) for k in a.COMPARE)
        for m in specs:
            b=a.encode(m)
            self.assertEqual(b.decode(),traverse.build(**m).dump())
            self.assertEqual(a.parse(b)[0],m)
            for paths in (x,g):
                expect=a.predict(m,paths)
                self.assertTrue(np.array_equal(expect,a.execute(b,paths)))
                self.assertTrue(np.array_equal(expect,traverse.execute(b.decode(),paths)))
                f=m.get('direction') if m['kind']=='key' else np.array(field).reshape((24,24))
                obs=[host.measure((m['kind'],f,-1),w) for w in paths]
                self.assertTrue(np.array_equal(expect,-np.asarray(obs)))
                self.assertEqual(a.fit(expect,obs),(-1,expect.size))
                self.assertEqual(traverse.fit(expect,obs),-1)

    def test_strict_reader(self):
        m=dict(kind='lag',field=[0,1]*288)
        for i,j in ((12,0),(15,421)):
            obj=json.loads(a.encode(m))
            obj['nodes'][i][2][j]^=1
            b=a.canonical(obj)
            if i==12:
                with self.assertRaises(ValueError):
                    a.parse(b)
            else:
                self.assertNotEqual(a.parse(b)[0],m)
        for target in ([[2,-2]],[[1,-1]]):
            z=np.array([[1,1]])
            self.assertEqual(a.fit(z,target)[0],1)
            self.assertEqual(traverse.fit(z,target),1)
        self.assertEqual(a.fees(16)['actions'],240)
        self.assertEqual(a.fees(32)['actions'],480)


if __name__=='__main__':
    unittest.main()
