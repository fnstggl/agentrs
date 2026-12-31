"""Falsification fixtures for orientation, ordering, probability, message and charge."""
from itertools import product
from fractions import Fraction as Q
import json
import unittest
if __package__:
    from . import reuse_check as r, guard_integration as exact
else:
    import reuse_check as r
    import guard_integration as exact


class Check(unittest.TestCase):
    def test_orbits_and_wiring(self):
        groups=[[i for i in range(16) if r.orientation(i)==code] for code in r.CODES]
        self.assertEqual(groups,list(map(list,r.s.CLASSES)))
        self.assertNotEqual(r.orientation(3),r.orientation(5))
        masks=[9,6,9,6,6]
        rows=[None]*167
        for i in range(16):
            rows[12+i*10]=['gather',0,[0]*8+[m>>b&1 for m in masks for b in range(4)]+[1]*4]
        encoded=lambda:json.dumps({'nodes':rows})
        self.assertEqual(r.extract(encoded()),6)
        rows[12][2][9]=1-rows[12][2][9]
        with self.assertRaises(ValueError):
            r.extract(encoded())

    def test_stopping_and_errors(self):
        prefixes={}
        for y in product(range(2),repeat=8):
            x,c=r.guard(y)
            self.assertEqual(r.a.tariff(x)['requests'],8)
            for j,t in enumerate(x):
                self.assertEqual(prefixes.setdefault(y[:j],t),t)
            v=sum(v==y[0] for v in y[3:])
            call=None
            if y[0]!=y[1] and y[2]==y[0]:
                call='Mesh' if v<2 else 'Stop' if v>=4 else None
            self.assertEqual(c,call)
        self.assertEqual(len(prefixes),255)
        for k in ('Mesh','Stop'):
            masks=(6,)*5 if k=='Mesh' else (7,)*5
            alternate='Stop' if k=='Mesh' else 'Mesh'
            for flip in (0,1):
                site=r.a.Site(0,masks,5,5,flip)
                self.assertEqual(r.exact_calls(site)[alternate],Q(135,8192))

    def test_content_and_fallback(self):
        g=341201
        donors={(g,k,n):(p,k+str(n)) for k,p in (('Mesh',7),('Stop',15)) for n in (16,32)}
        offers=r.packets_for('guard',g,'Mesh','Stop',donors)
        self.assertEqual(offers['gate_intact_16'],(7,'Mesh16',7))
        self.assertEqual(offers['gate_opposite_32'],(15,'Stop32',None))
        self.assertEqual(offers['wrong_16'],(15,'Mesh16',15))
        self.assertEqual(offers['deleted_16'],(None,'Mesh16',None))
        self.assertEqual(offers['restore_16'],offers['intact_16'])
        self.assertEqual(offers['guard_only'],(None,None,7))
        self.assertEqual(r.packets_for('flat',g,'Stop',None,donors)['wrong_16'],(0,'Stop16',0))
        self.assertEqual(r.prior(15),r.prior(0))
        self.assertEqual(r.prior(None),r.prior(0))
        self.assertAlmostEqual(r.prior(6)[4],2/3)
        aliases=exact.match(donors,g,'Mesh')
        self.assertEqual(aliases['gate_opposite_32'],'none')
        self.assertEqual(aliases['gate_intact_16'],'gate_stop')

    def test_exact_relation(self):
        x,c,models=exact.synthesize((0,1,0,0,0,0,0,1))
        self.assertEqual((c,x[-1]),('Stop',[0,2,5,9,10]))
        self.assertEqual(models[7],models[None])
        self.assertEqual(models[None][0],2145)
        _,c,models=exact.synthesize((0,1,0,0,1,1,1,1))
        self.assertEqual(c,'Mesh')
        self.assertNotEqual(models[6],models[None])
        self.assertEqual(exact.guard_risk.rounded(5,2,0),2)
        self.assertEqual(exact.guard_risk.rounded(7,2,0),4)

    def test_tape_mutation(self):
        rows=r.records('recipient-guard')
        key=(341200,'Stop')
        t=rows[key]
        r.acquire('guard',key,t)
        t['bill']['actions']-=1
        with self.assertRaises(ValueError):
            r.acquire('guard',key,t)
        t['bill']['actions']+=1
        t['data']['events'][3]['prefix']='0'*64
        with self.assertRaises(ValueError):
            r.acquire('guard',key,t)

    def test_grade_mutation(self):
        k=(341200,'Mesh')
        t=r.records('recipient-guard')[k]
        g=r.records('goals-reuse')[k]
        m=r.records('transfer-guard')[k]['arms']['intact_16']['8']
        v=r.records('grade-transfer-guard')[k]['arms']['intact_16']['8']
        r.check_grade(t,g,m,v)
        v['z'][13]^=1
        with self.assertRaises(ValueError):
            r.check_grade(t,g,m,v)


if __name__=='__main__':
    unittest.main()
