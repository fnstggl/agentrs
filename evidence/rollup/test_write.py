import unittest
import numpy as np
from lab.context_credit import observations
from lab.induce import initialize
from lab.compose_log import write,COUNT
from lab.rollup import validate,trace,orientation,predict,build


class Assembly(unittest.TestCase):
    def test_grammar(self):
        x = np.array(observations(926410)[:16])
        y = trace(['delta',['max',2,0]],x)
        for policy in ('flat','correlation',initialize('live')):
            programs,record = write(x.tolist(),y.tolist(),policy)
            self.assertEqual(len(programs),COUNT)
            self.assertEqual(sum(event['rows'] for event in record['choices']),8*COUNT)
            for i,t in enumerate(programs):
                self.assertEqual(validate(t),(7,2))
                z = trace(t,x)
                s,e = orientation(z,y)
                self.assertEqual((record['signs'][i],record['costs'][i]),(s,min(e)))
                if i==record['winner']:
                    np.testing.assert_array_equal(predict(build(t).dump(),x),z)
                    self.assertEqual(min(e),min(record['costs']))

    def test_sign(self):
        x = observations(926415)[:16]
        y = trace(['sum3',1],np.array(x))
        model = initialize('live')
        self.assertEqual(write(x,y.tolist(),model)[0],write(x,(-y).tolist(),model)[0])
