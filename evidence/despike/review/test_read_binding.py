"""Adverse changes to supplied donor and receiver data and clean operand checks."""
import gzip
import json
import unittest
import numpy as np
if __package__:
    from . import read_binding as R
else:
    import read_binding as R


class Binding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case=json.loads(gzip.decompress((R.W.HERE/'reuse.json.gz').read_bytes()))[3]

    def test_primitives(self):
        # An age collision in another slot must displace ascending old ages.
        s=[[0,2,8],[1,3,5],[6,7,11]]
        self.assertEqual(R.replace(s,0,[2,5,6]),[[0,1,3],[2,5,6],[7,8,11]])
        a=R.pack(s,'intact')
        self.assertEqual(a.hex(),'03000208ffff')
        self.assertEqual(R.translate(a,a.hex()),[7,9,15])
        for bad in ('','03000208ff00','03000208ffffff'):
            with self.assertRaises(ValueError):
                R.translate(a,bad)

    def test_sensor(self):
        row=self.case
        g,k=row['g'],row['k']
        t=row['tape']
        s,r=R.target(g,k)
        with self.assertRaises(ValueError):
            R.purchase(t,g,k,s,r^1)
        with self.assertRaises(ValueError):
            R.purchase(dict(t,moves=7*37),g,k,s,r)

    def test_edited_wire(self):
        s=[list(range(i,i+5))for i in (0,5,10)]
        raw,wire,altered=R.body(s,'removed')
        q=[0,2,5,6,7]
        inputs=np.zeros((1,32),dtype=int)
        inputs[:,q]=7
        self.assertEqual(R.apply(s,inputs).item(),0)
        self.assertEqual(R.apply(altered,inputs).item(),7)
        tests=R.W.goals(2416781)
        x=[inputs[0,::-1].tolist()+[0]*3]
        with self.assertRaises(ValueError):
            R.vmrun(raw,s,x,tests)

    def test_option_mutation(self):
        row=self.case
        t=row['tape']
        w=row['arms']['intact']['work']
        x,y=R.roll(t['x']),np.ravel(t['y'])
        local,cost=R.local_check(w,x,y)
        for edited in (dict(w,options=''),dict(w,borrow=0),dict(w,force=True),dict(w,ticks=0)):
            with self.assertRaises(ValueError):
                R.choose(edited,x,y,local,cost,w['ages'],False)


if __name__=='__main__':
    unittest.main()
