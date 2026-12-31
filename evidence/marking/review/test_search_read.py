import unittest
import numpy as np
if __package__:
    from . import search_machine as m,search_sites as s
else:
    import search_machine as m,search_sites as s


class SearchTest(unittest.TestCase):
    def test_separation(self):
        first,second = [m.INDEX[t] for t in [(0,1,2,3),(4,5,6,7)]]
        for mode in (0,1):
            code = [8,second,1-mode,s.LITERAL+first]
            vm = m.direct(code,False)
            word = [[1,0,16,256,0,0,0,0],[17,256,0,0,0,0,0,0]]
            self.assertTrue(np.array_equal(m.execute(vm,word),m.a.marks((mode,*range(9)),word)))
            bad = m.separate(vm,1,m.direct(code,True),1)
            self.assertFalse(bad['exact'])
            self.assertEqual(len(bad['word']),4 if mode==0 else 3)
            self.assertTrue(m.separate(vm,1,vm,1)['exact'])

    def test_all_edits(self):
        # A memory with shared fields, literals, both pair polarities and no-op.
        for index in (-1,0,13,24,155,156,287,288,12167):
            for pos in range(3):
                code = [0,0,pos,index]
                for op in ('cut','track','sham'):
                    compiled = m.compact(m.expression(code,op))
                    table = m.instructions(compiled,index>=288 and pos>0)
                    direct = m.direct(code,op=='cut')
                    self.assertTrue(all(np.array_equal(u,v) for u,v in zip(table,direct)))

    def test_fixed_lookup(self):
        words = [[0]*8,[4095]*8,[27*i for i in range(8)]]
        truth = [[1-(q>>2&1) for q in order] for order in words]
        led = s.Prefix(words,truth)
        self.assertEqual(led.floor,0)
        self.assertEqual(len(led.rows),0)
        self.assertEqual(led.note(words,truth)['bank'],0)

    def test_unseen_binding(self):
        rng = np.random.default_rng(61237)
        x = rng.integers(4096,size=(32,8))
        x[0],x[1] = 0,4095
        for parallel in (0,1):
            y = m.a.marks((parallel,*range(9)),x).astype(int)
            data = s.Prefix(x,y)
            j = m.INDEX[(4,5,6,7)]
            loc = int(np.flatnonzero((data.rows==[8,j]).all(1))[0])
            offer,_ = data.offer(3*loc+1-parallel)
            self.assertEqual(offer['loss'],0)
            self.assertGreater(offer['exact'],0)
            result = m.execute(m.direct(offer['code'],False),x)
            self.assertTrue(np.array_equal(result,y))


if __name__=='__main__':
    unittest.main()
