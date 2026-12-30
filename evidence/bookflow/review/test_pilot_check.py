"""Finite-support and archive mutation checks on the registered tapes."""
from copy import deepcopy
from functools import lru_cache
import unittest
import numpy as np

if __package__:
    from . import pilot_check as p
else:
    import pilot_check as p
a = p.a


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial = p.group(0)
        cls.public = a.public(0)
        cls.design = a.tapes(0,'quadrature',32,24)
        cls.goals = a.tapes(0,'goals',128,24)

    def test_factorization(self):
        # Use ordinary mixed-key, same-key and late tapes.
        rules = a.templates()
        self.assertEqual((len(rules),a.TOTAL),(1058,5997608))
        for records in (self.public['commission'][:1],self.public['offered'][0][:2],self.goals[:1]):
            gold = np.array([[a.scan(rule,t) for t in records] for rule in rules])
            for flip in (0,1):
                np.testing.assert_array_equal(gold^flip,a.forecast(rules,records,flip))

    def test_inversion(self):
        path = self.initial[5]['paths']['feedback']
        support,flip,cost = a.initialize(path['paid'])
        self.assertEqual((support,flip),([('keep',)],1))
        observed = np.array([[0,0,0,0]])
        self.assertEqual(p.fit(observed,np.array([[1,0,1,0]])),([0,0],[[2,2],[0,0]]))

    def test_ambiguous(self):
        h = 4
        for ix,n in ((2,5),(3,2)):
            row = p.group(h)[ix]
            proof = p.conflict(row,tuple(row['spec']),a.public(h),a.tapes(h,'quadrature',32,24))
            self.assertEqual(len(proof['support']),n)
            self.assertNotEqual(proof['host'],proof['choice'])
            self.assertNotEqual(proof['unused'][1],0)

    def test_binding_breaks(self):
        pristine = self.initial[0]['paths']['feedback']
        a.inverse(pristine,self.public,self.design,'feedback')
        for field in ('predictions','prefix','tape','index','scores','commitment'):
            path = deepcopy(pristine)
            path['events'][1][field] = None
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'choice or forecast'):
                a.inverse(path,self.public,self.design,'feedback')

    def test_deployment_breaks(self):
        row = self.initial[4]
        for path,value,reason in (
            (['cold16','covers'],False,'coverage'),
            (['selection','32','space'],'wrong','selection'),
            (['results','32','first','votes'],[],'deployment grades'),
            (['results','16','medoid','terminal'],-1,'deployment grades'),
            (['results','16','start','hash'],'changed','deployment grades')):
            trial = deepcopy(row)
            place = trial['paths']['passive']
            for key in path[:-1]:
                place = place[key]
            place[path[-1]] = value
            with self.subTest(field=path),self.assertRaisesRegex(ValueError,reason):
                p.inspect(trial,('keep',),self.public,self.design,self.goals)


if __name__=='__main__':
    unittest.main()
