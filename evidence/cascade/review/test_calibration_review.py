"""Small deterministic boundary, falsification and counterexample checks."""
from fractions import Fraction
import unittest
import numpy as np

if __package__:
    from . import calibration_review as a
else:
    import calibration_review as a


class Calibration(unittest.TestCase):
    def test_rounding(self):
        for d in (2,8):
            for n in range(-192,193):
                self.assertEqual(a.even(n,d),round(Fraction(n,d)))
        for op in range(4):
            for u in range(-8,9):
                values=[a.transform(op,u,v) for v in range(-12,13)]
                self.assertEqual(values,sorted(values))

    def test_latches(self):
        x=a.Frames([[[0,c,0,0,0] for c in (2,-1,1,-2,0,0)]])
        g=[[1,0,0],[1,1,1],[1,2,0],[1,3,1]]
        output,_,cells=a.execute(a.assemble(a.code(g)),x.inputs)
        self.assertEqual(cells,2)
        self.assertEqual(output.tolist(),[[0,6,-4,3,-6,1]])
        self.assertTrue(np.array_equal(x.predict([g])[0],output))

    def test_hidden_saturation(self):
        # A sparser version of the recorded witness. The first two rows are zero.
        tape=[[0]*5,[0]*5,[0,2,0,0,0],[0,2,0,0,0],[0,-2,0,0,0],[-2,-1,0,0,-2]]
        unit=a.archive(1)[0][1]
        self.assertEqual(unit['kind'],'smooth')
        trial=a.Frames([tape])
        def final(program):
            xyz,_,_=a.execute(a.assemble(a.code(program)),trial.inputs)
            self.assertTrue(np.array_equal(trial.predict([program])[0],xyz))
            return int(xyz[0,-1])+unit['head']
        self.assertEqual(final(unit['host']),-14)
        for p in unit['paths'].values():
            for key,n,suffix in (('frozen','16',''),('rebuilt','32','32')):
                for name in ('inverse','vote'):
                    self.assertEqual(p['scores'][n][name+suffix]['perfect'],128)
                    self.assertEqual(final(p[key][name]),-13)

    def test_projection_closure(self):
        features=a.support()
        self.assertEqual(len(features),125)
        self.assertEqual(len({(v[2],v[3]) for v in features}),25)

    def test_tampered_forecast(self):
        row=a.archive(1)[0][1]
        data,_,_=a.stimuli(1)
        trial=row['paths']['active']
        trial['session']['commits'][0]['scores'][0]+=1
        with self.assertRaisesRegex(ValueError,'forecast'):
            a.purchase(data,'active',trial)

    def test_changed_program(self):
        unit=a.archive(2)[0][0]
        data,design,words=a.stimuli(2)
        unit['paths']['fixed']['frozen']['inverse']=[]
        with self.assertRaisesRegex(ValueError,'frozen lock'):
            a.run_case(unit,unit['host'],unit['head'],data,design,words)


if __name__=='__main__':
    unittest.main()
