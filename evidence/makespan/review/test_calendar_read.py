"""Adverse fixtures for the independent readers. No additional acquisition."""
import unittest
from pathlib import Path
from itertools import permutations
if __package__:
    from . import calendar_read as m,incidence as f,lock_read as d,aggregate_read as a
else:
    import calendar_read as m,incidence as f,lock_read as d,aggregate_read as a


class Calendars(unittest.TestCase):
    def test_duration_and_release(self):
        p=[[0,1],[1,2],[2,3],[0,4]]+[[1,2]]*20
        w=[[],[7]*20,[7,15],[15,7],[7,23],[7,15,7]]
        for k,z in [('Coupled',[0,320,32,32,16,48]),('Handoff',[0,168,32,16,16,32])]:
            h=dict(kind=k,v=p,bit=0)
            self.assertEqual(z,m.counts(h,w))
            self.assertEqual(z,m.execute(m.build(h),w)[0])

    def test_invalid(self):
        for w in ([True],[192],[-1],[7]*11):
            self.assertRaises(ValueError,m.tariff,[w])
        h=dict(kind='Handoff',v=m.NORMAL,bit=0)
        self.assertRaises(ValueError,m.execute,m.build(h),[[7]*21])
        self.assertRaises(ValueError,m.build,dict(h,v=m.NORMAL[:-1]+[[3,3]]))
        self.assertRaises(ValueError,m.build,dict(h,bit=5))

    def test_direction_and_alias(self):
        h=[[0,1],[1,2]]+[[2,0]]*22
        t=[[0,1],[0,2]]+[[0,3]]*22
        cd,od=a.errors(h,t)
        self.assertEqual(cd,0)
        self.assertGreater(od,0)
        self.assertNotEqual(d.folded(h),d.folded(t))
        self.assertEqual(m.total([7,15],'Coupled',h),m.total([7,15],'Coupled',t))
        self.assertNotEqual(m.total([7,15],'Handoff',h),m.total([7,15],'Handoff',t))

    def test_equivalence_counts(self):
        # Enumerate two ordered edges on eight labels. The two-coordinate
        # equality pattern gives seven directed or three unordered cases.
        pairs=list(permutations(range(8),2))
        unique={tuple(map(tuple,d.folded([list(x),list(y)]))) for x in pairs for y in pairs}
        overlap={len(set(x)&set(y)) for x in pairs for y in pairs}
        self.assertEqual(f.suffix(True,0,0,2),len(unique))
        self.assertEqual(f.suffix(False,2,1,1),len(overlap))
        self.assertEqual(f.suffix(False,0,0,2),len(overlap))
        self.assertEqual(f.suffix(False,8,0,2),28**2)
        self.assertEqual(len(f.branches(False,2,2)),3)

    def test_resealed_price_and_bill(self):
        row=m.archive(Path('makespan'),'tapes','passive')[0]
        x,y=m.evidence(row,'passive')
        row['bill']['16']['actions']+=1
        self.assertRaisesRegex(ValueError,'tariff',m.evidence,row,'passive')
        row['bill']['16']['actions']-=1
        y[3]=y[3]+1
        row['sha']=m.sha([x,y])
        self.assertRaisesRegex(ValueError,'prices',m.evidence,row,'passive')

    def test_frozen_swap(self):
        root=Path('makespan')
        x=m.archive(root,'tapes','passive')[0]
        lock=m.archive(root,'search','passive')[0]
        g=m.archive(root,'grade-search','passive')[0]
        g['caps']['frozen']['base']['sha']='00'*32
        self.assertRaisesRegex(ValueError,'raw',d.case,x,lock,g,'passive','search')


if __name__=='__main__':
    unittest.main()
