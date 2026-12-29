import unittest
from lab.posterior import revise,signature
from lab.cost import Meter

class Revise(unittest.TestCase):
    def test_support(self):
        initial=dict(graph=[[0]*4],labels=[0])
        alt=dict(graph=[[0,1,0,0],[0]*4],labels=[0,1])
        alias=dict(graph=[[0,1,0,0],[0]*4],labels=[0,0])
        self.assertEqual(signature(initial),signature(alias))
        evidence=[((1,),(0,1))]*3
        def post(group,obs,other=()):
            return revise(initial,group,other,obs,Meter(),reserve=1)
        a=post([alt],evidence)
        self.assertEqual(a,post([alt]*96+[alias],evidence))
        self.assertEqual(a[0]['kind'],'edit')
        self.assertEqual(post([alt],[((1,),(0,0))]*3)[0]['kind'],'keep')
        self.assertEqual(post([alt],[])[0]['kind'],'keep')
        self.assertEqual(post([],evidence,[alt])[0]['kind'],'edit')
        self.assertNotIn('edit',[r['kind'] for r in post([],evidence)])
        self.assertAlmostEqual(sum(r['p'] for r in a),1.)
        self.assertIn('scratch',[r['kind'] for r in a])
        self.assertIn('noise',[r['kind'] for r in a])
