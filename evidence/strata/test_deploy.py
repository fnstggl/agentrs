import unittest
import numpy as np
from . import host,soft,pilot
from .compile import OLD,build
from .judge import grade


class Test(unittest.TestCase):
    def test_deploy(self):
        h=88267
        a,b,c=host.public(h)
        tests=host.goals(h)
        for k in ('recovery','code'):
            ref,f=host.group(h)[k]
            paid=[[q,host.read(ref,f,q)] for q in a+b+c]
            basic=lambda g:pilot.digest(build(g).dump().encode())
            x=soft.pack(np.zeros((193,193)))
            binary=pilot.digest(soft.build(x).dump().encode())
            obj=dict(paid=paid,scores={},fits={},soft=dict(fits={}),exact=dict(fits={}))
            for n in ('16','32'):
                obj['fits'][n]=dict(graphs=dict(start=OLD),exports=dict(start=basic(OLD)))
                obj['soft']['fits'][n]=dict(spec=x,keep=False,hash=binary,raw_hash=binary)
                obj['exact']['fits'][n]=dict(spec=None,keep=f,raw_hash=None,hash=basic(OLD) if f else None)
            pilot.grade({'example':obj},ref,f,tests)
            z=obj['scores']['32']
            self.assertEqual(z['reference']['iid'],[512,0])
            self.assertTrue(z['raw_exact']['missing'])
            self.assertEqual(z['start']['equivalent'],bool(f))
            self.assertEqual(z['soft']['head'],f)
            self.assertEqual(z['soft']['pred'],z['soft32']['pred'])

    def test_head(self):
        with self.assertRaises(ValueError):
            grade(None,[[[192]*32,2]],[],[],{})


if __name__=='__main__':
    unittest.main()
