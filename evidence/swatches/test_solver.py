import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from . import records,buy,fit,host,service


class Recovery(unittest.TestCase):
    def test_search(self):
        t=buy.acquire(927185,'Consensus','balanced')
        for m in fit.SEARCH:
            s,z=fit.infer(t['x'][:16],t['y'][:16],m)
            for row in z['terminal']:
                f=host.flags([row[0],row[1:65]],0,t['x'][:16])
                e=int((f!=t['y'][:16]).sum())
                self.assertEqual(min(e,512-e),row[65])
            self.assertEqual(z['terminal'][z['rank']][:65],[s[0],*s[1]])

    def test_references(self):
        for name,names in [('star',30),('spread',64)]:
            t=buy.acquire(922930,'Anchor',name)
            z=buy.acquire(922930,'Consensus',name)
            self.assertEqual(t,z)
            self.assertEqual(len(set(sum(t['x'][:16],[]))),names)
            for n in (16,32):
                pairs={tuple(sorted(w[j:j+2])) for w in t['x'][2:n] for j in range(0,32,2)}
                self.assertEqual(len(pairs),16*(n-2))

    def test_trajectory(self):
        t=dict(buy.acquire(957925,'Consensus','active'),g=957925,k='Consensus')
        buy.replay(t,'active')
        z=fit.unit(t,('challenge','identity'))
        q=service.unit(t,z)
        self.assertEqual(q['methods']['increment'][16]['state']['n'],15)
        self.assertEqual(q['methods']['increment'][24]['state']['n'],24)
        v=q['methods']['fresh'][32]
        correct=host.flags(*host.device(t['g'],t['k']),host.goals(957925))
        f=host.flags(v['spec'],t['y'][0][0],host.goals(957925))
        self.assertTrue((correct==f).all())
        t['y'][0][0]^=1
        with self.assertRaises(ValueError):
            buy.replay(t,'active')

    def test_resume(self):
        with TemporaryDirectory() as d:
            seen=[]
            def draw(g,k):
                seen.append((g,k))
                return dict(buy.acquire(g,k,'balanced'),g=g,k=k)
            with patch.object(records,'ROOT',Path(d)),patch.object(records,'CACHE',Path(d)):
                records.archive('one',draw,stop=9,start=937102)
                records.archive('one',draw,start=937102)
                self.assertEqual(seen,records.units(937102))
                records.archive('other',draw,start=937102)
                self.assertEqual(records.path('one').read_bytes(),records.path('other').read_bytes())
