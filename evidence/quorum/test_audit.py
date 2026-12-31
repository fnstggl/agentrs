"""Adjudicate the two residual errors and challenge the release boundary."""
from copy import deepcopy
import json
import unittest
from . import host,grade
from .records import ROOT,FIRST,read,canonical,digest
from .review.read_world import check


class Projection(unittest.TestCase):
    def test_counts(self):
        extra=json.loads((ROOT/'extended.json').read_bytes())
        consumed=set()
        for b in ('rival','balanced','active','code'):
            a=read('audit-'+b)
            v=read('challenge-'+b)
            for i,z in a.items():
                if i[1] not in ('Relay','Lag'):
                    continue
                for n,row in z['results'].items():
                    if not row['verified']:
                        key=b+'-'+str(i[0])+'-'+i[1]+'-'+n
                        self.assertEqual(extra[key]['parent'],digest(canonical(row)))
                        row=extra[key]
                        consumed.add(key)
                    body=v[i]['arms']['compatible'+('-cold' if n=='32' else '')]
                    self.assertTrue(row['verified'])
                    self.assertEqual(body['sha'],row['artifact'])
                    self.assertEqual(row['n'],sum(body['work']['counts']))
                    self.assertEqual(row['structures'][row['competitor']],body['s'])
                    for s in row['structures']:
                        check(s)
                    if b=='rival':
                        self.assertEqual(row['upper'],row['selected'])
        self.assertEqual(consumed,set(extra))

    def test_two_errors(self):
        a=read('audit-rival')
        t=read('buy-rival')
        for j,w in ((1,13),(5,None)):
            i=FIRST+j,'Lag'
            r=a[i]['results']['16']
            self.assertEqual((r['n'],r['goal_classes']),(2,2))
            c=t[i]['y'][0]//4095
            d,e=[(s,'Lag',c)for m,s in r['structures']]
            diff=lambda n:[v for v in range(4096)if host.answer(d,v,n)!=host.answer(e,v,n)]
            if w is not None:
                self.assertEqual(t[i]['x'][16],w)
                self.assertEqual(len(diff(2)),256)
                self.assertEqual([host.answer(z,w)for z in (d,e)],[3519,3583])
            else:
                self.assertFalse(diff(2))
                self.assertEqual([host.answer(z,514,1) for z in (d,e)],[4087,4095])
                self.assertEqual([host.answer(z,35,3) for z in (d,e)],[1907,1915])
                self.assertEqual([len(diff(j)) for j in (1,3,5)],[1024,1216,978])

    def test_wrong_deadline(self):
        i=FIRST,'Lag'
        t=read('buy-balanced')[i]
        body=read('base-balanced')[i]
        altered=deepcopy(body)
        altered['arms']['minimum']=body['arms']['minimum-cold']
        with self.assertRaisesRegex(ValueError,'fit input'):
            grade.evaluate(t,altered,False)

    def test_ceiling(self):
        a=read('domain-base-balanced')
        for i,v in a.items():
            self.assertEqual(v['rows']['minimum-cold/32']['misses'],[0,0,0])
