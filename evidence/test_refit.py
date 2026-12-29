import unittest,json
from lab.refit import choose,refit,cross
from lab.posterior import predict
from lab.cost import Meter

class Refit(unittest.TestCase):
    def test_frozen(self):
        m=Meter()
        a=dict(graph=[[0]*4],labels=[0])
        b=dict(graph=[[0,1,0,0],[0,1,0,0]],labels=[0,1])
        texts=[(i,j) for i in range(4) for j in range(4)]
        queries=[(j,i,j) for j,i in texts]
        def data(labels):
            return [(w,predict(dict(b,labels=labels),w)) for w in texts]
        A,B=data([0,1]),data([3,2])
        before=json.dumps([a,b])
        plans=choose([a,b],[.2,.8],texts,queries,m,123)
        self.assertEqual(plans['simulation']['index'],1)
        self.assertGreater(plans['simulation']['scores'][1],plans['simulation']['scores'][0])
        fixed=plans['simulation']['geometry']
        p=refit(fixed,A,m)
        q=refit(fixed,B,m)
        self.assertEqual(p['graph'],q['graph'])
        self.assertTrue(set(p['labels']).isdisjoint(q['labels']))
        self.assertEqual(before,json.dumps([a,b]))
        self.assertEqual(json.dumps(b['graph'],separators=(',',':')),fixed)
        report=cross([a,b],A,B,queries,m,123)
        self.assertEqual(len(report),2)
        for fold in report:
            self.assertEqual(fold['simulation']['geometry'],fixed)
        self.assertGreater(m.bill().fits,4)
        self.assertGreater(m.bill().simulations,0)
        fresh32=[(w,predict(b,w)) for w in queries]
        larger=refit(fixed,A+fresh32,m)
        self.assertEqual(larger,p)
        independent=[(i,1,0,j) for i in range(4) for j in range(4)]
        self.assertTrue(all(predict(larger,w)==predict(b,w) for w in independent))
        for fold,labels in zip(report,([3,2],[0,1])):
            self.assertEqual(fold['simulation']['fresh']['labels'],labels)
        with self.assertRaises(ValueError):
            choose([a,b],[.9,.2],texts,queries,m,123)
