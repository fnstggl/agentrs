"""Local break tests of historical screen reconstruction, no new draws."""
from copy import deepcopy
import unittest
import numpy as np

if __package__:
    from . import reader as r
else:
    import reader as r


class Screen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source,records,_ = r.files()
        case = 862000,'nested'
        cls.original,cls.row = source[case],records[case]
        cls.base,cls.goal = r.world(*case)
        cls.bank = r.script_bank(cls.base)
        cls.short = source[862008,'nested'],records[862008,'nested']

    def test_replay(self):
        r.inspect(self.original,self.row,self.base,self.bank,self.goal)

    def test_breaks(self):
        for field,bad,msg in [
            ('source','x','historical source'),
            ('paid','x','observations'),
            ('stats.16.filter_steps',0,'bank or costs'),
            ('stats.32.bank','x','bank or costs'),
            ('stats.16.covered',False,'bank or costs'),
            ('caps.16.main.head',[],'grade or witness 16'),
            ('caps.16.start.shortest',None,'grade or witness 16'),
            ('caps.32.main.q',-1,'grade or witness 32'),
            ('graphs.main',[],'selections')]:
            with self.subTest(field=field):
                row = deepcopy(self.row)
                obj = row
                *path,key = field.split('.')
                for part in path:
                    obj = obj[part]
                obj[key] = bad
                with self.assertRaisesRegex(ValueError,msg):
                    r.inspect(self.original,row,self.base,self.bank,self.goal)

    def test_decisions(self):
        data = r.transcript(self.original['fixed'],self.row['key'],self.goal)
        survivors,_ = r.filter_bank(self.base,self.bank,data[:16])
        choices,info,kept = r.rank(self.base,survivors,data[:16],len(self.bank))
        duplicate = np.vstack([survivors]+[survivors[:1]]*96)
        others,other,kept2 = r.rank(self.base,duplicate,data[:16],len(self.bank)+96)
        self.assertEqual((choices,kept),(others,kept2))
        for name in ('votes','bank','ranking_steps'):
            self.assertEqual(other[name],info[name])
        no_reset = [[[],[(self.base['labels'][0]+1)%4]]]
        empty,steps = r.filter_bank(self.base,self.bank,no_reset)
        self.assertEqual((len(empty),steps),(0,0))

    def test_impossible_refit(self):
        original,row = self.short
        _,target = r.world(862008,'nested')
        data = r.transcript(original['fixed'],862008,target)
        seven = row['graphs']['historical']
        eight = row['graphs']['historical32']
        self.assertEqual((len(seven),len(eight)),(7,8))
        w,lamps = data[19]
        self.assertEqual(w[:6],[3,3,0,3,1,1])
        self.assertEqual((r.path(seven,[])[-1],r.path(seven,w[:6])[-1]),(0,0))
        self.assertEqual((lamps[0],lamps[6]),(2,3))
        self.assertFalse(r.grade(seven,data,target)['observed_fit'])
        self.assertEqual(eight,target['graph'])
        self.assertTrue(r.grade(eight,data,target)['exact'])
        self.assertTrue(r.minimal(eight,target['labels']))
        reached = [0]
        for s in reached:
            for v in eight[s]:
                if v not in reached:
                    reached.append(v)
        self.assertEqual(len(reached),8)

    def test_shortest(self):
        g = [[1]*4,[2]*4,[2]*4]
        a,b = [1,1,2],[1,1,3]
        self.assertEqual(r.split(g,a,g,b),[0,0])
        self.assertEqual(r.split(g,a,g,b,prefix=[3]),[0])
        self.assertEqual(r.split(g,a,g,b,prefix=[3,2]),[])
        self.assertIsNone(r.split(g,a,g,a))
        self.assertEqual(r.hits(g,a,g,b,1),4)
        self.assertEqual(r.hits(g,a,g,b,9),0)
        # The third state is unseen and the second has a two-way tie.
        self.assertEqual(r.refit(g,[[[0],[1,3]],[[1],[1,2]]]),[1,2,0])


if __name__=='__main__':
    unittest.main()
