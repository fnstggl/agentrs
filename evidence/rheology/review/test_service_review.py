"""Injected defects for the independent service reader. No archive edits."""
from copy import deepcopy
from collections import Counter
import unittest

if __package__:
    from . import service_review as a
else:
    import service_review as a


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=a.n.networks(20)['live']
        cls.row=a.service_rows()[0][0]
        cls.src=a.d.archive('live')[0][0]

    def test_service(self):
        for path,error in [
            (('paid',),'source'),
            (('runs','multi','order',0),'execution order'),
            (('runs','multi','block','retained','prior'),'prior or loader'),
            (('runs','multi','block','retained','output',0,'n'),'request size'),
            (('runs','multi','block','retained','output',0,'cpu'),'clock types'),
            (('runs','multi','block','retained','output',0,'paid'),'prefix digest'),
            (('runs','multi','block','retained','output',0,'events'),'meter'),
            (('runs','multi','block','retained','output',0,'words'),'meter'),
            (('runs','multi','block','retained','output',0,'output',3,0),'deployment'),
            (('runs','multi','block','retained','output',0,'encoded'),'encoded bytes'),
            (('runs','multi','block','retained','output',0,'missed'),'deadline'),
            (('runs','multi','block','retained','output',0,'correct'),'quality'),
            (('runs','multi','block','memo','output',1,'stored'),'resident state'),
            (('runs','multi','block','sufficient','output',3,'stored'),'resident state'),
        ]:
            obj=deepcopy(self.row)
            cell=obj
            for k in path[:-1]:
                cell=cell[k]
            cell[path[-1]]=-1
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,error):
                a.verify(obj,self.src,self.model,Counter())

    def test_decreasing(self):
        row=self.row['runs']['multi']['block']['retained']['output'][0]
        with self.assertRaisesRegex(ValueError,'cumulative clock'):
            a.timeline(row,4,1,(row['cpu']+1,0))


if __name__=='__main__':
    unittest.main()
