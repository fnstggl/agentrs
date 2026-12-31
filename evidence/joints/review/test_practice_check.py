"""Synthetic errors and subgroup checks on public practice records."""
import copy
from pathlib import Path
import os
import unittest
import numpy as np

if __package__:
    from . import practice_check as p
else:
    import practice_check as p


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(os.environ['JOINTS_DIR']) if 'JOINTS_DIR' in os.environ else Path(p.__file__).resolve().parents[1]
        cases,models=p.load(root)
        cls.record=cases[0]
        cls.model=models[0]
        cls.wire=p.wire_likelihood()
        joint,den=p.likelihood()
        cls.math=p.fit(cls.record['y'],0,joint/den)

    def test_errors(self):
        altered=copy.deepcopy(self.record)
        altered['y'][437][7]^=1
        with self.assertRaisesRegex(ValueError,'response'):p.validate(altered,0)
        altered=copy.deepcopy(self.record)
        altered['x'][4][2]=12
        with self.assertRaisesRegex(ValueError,'sweep'):p.validate(altered,0)

    def test_trajectory(self):
        for key in ('commit','step','final'):
            altered=copy.deepcopy(self.model)
            if key=='commit':
                altered['details']['early_shuffled']['commit']='x'
            elif key=='step':
                altered['details']['late']['steps'][39]['objective']+=.0001
            else:
                v=altered['priors']['early']
                v[0],v[1]=v[1],v[0]
            with self.assertRaises(ValueError):
                p.check_fit(altered,0,self.math)
                p.check_steps(self.record,altered,self.math,self.wire)

    def test_sensor(self):
        # A single calibrated measurement pair has probabilities .1275
        # for equal answers and .3725 for differing answers.
        values,den=p.likelihood(True,0)
        np.testing.assert_array_equal(400*values,
            np.outer([51,149,149,51],np.ones(7,dtype=np.int64))*den)
        table,den=p.likelihood()
        s=p.sensitivity(table,den)
        self.assertEqual(s['rank'],dict(double=7,single=7,no_calibration=5,tail_count=5))
        self.assertEqual(p.GROUP['distinct'],2146)


if __name__=='__main__':
    unittest.main()
