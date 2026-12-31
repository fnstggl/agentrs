"""Synthetic checks of controls, incidence, state, receipts and witnesses."""
import copy
from itertools import product
import unittest

if __package__:
    from . import fields as f, visibility_check as v
else:
    import fields as f
    import visibility_check as v


class Visibility(unittest.TestCase):
    def test_exhaustive_links(self):
        writes = [(i+1)%7 for i in range(21)]
        reads = [i//3 for i in range(21)]
        for how in ('last','total'):
            spec = [how,0,writes,reads]
            words,expected = [],[]
            for i,j,n in product(range(21),range(21),(1,2)):
                suffix = [f.diagnostic(j),154+j]
                packed = [7*(i+1)+2]*n
                words.extend([[0]+packed+suffix, [6]+[7]*(5-n)+packed+suffix])
                value = (2 if how=='last' else 2*n) if writes[i]==reads[j] else 0
                expected.extend([f.arithmetic(j%7,suffix[0],value)]*2)
            trace,_,_ = f.replay(spec,words)
            self.assertEqual(f.final(trace),expected)
            # Reassign every hidden name. Every observed transition must survive.
            renamed = [how,0,*[[(3*z+2)%7 for z in t] for t in (writes,reads)]]
            self.assertEqual(f.simulate(renamed,words),trace)
        for j in range(7):
            self.assertEqual(len({f.arithmetic(j,f.diagnostic(j),z) for z in (0,2,4)}),3)

    def test_controls_and_sign(self):
        for shift,reverse in product(range(7),(False,True)):
            a,_,_ = f.replay(['flat',shift,[],[]],f.START)
            z = f.final(a,reverse)
            self.assertEqual(z[0],5 if reverse else 1)
            self.assertEqual(6-z[1] if reverse else z[1], (1,5,6,0,4,3,2)[shift])
        self.assertEqual(f.orient([2,2],[1,5]),(False,[4,4]))

    def test_repeated_accept_and_saturation(self):
        # Writer 0 and reader 2 share slot 2. Reading key 2 never writes.
        a = [(i+2)%7 for i in range(21)]
        b = [i%7 for i in range(21)]
        words = [[1,12,0,156,0,156,10,0,156,7,0,156],[0,156]]
        for how,want in [('last',[5,5,3,0]),('total',[5,5,6,6])]:
            trace,_,_ = f.replay([how,0,a,b],words)
            self.assertEqual([trace[0][i] for i in (3,5,8,11)],want)
            self.assertEqual(trace[1][-1],0)

    def test_accounting(self):
        x = f.START+[[3,5,6,7,174,169]]
        cost = f.billing(x)
        self.assertEqual(cost['legacy_buttons'],6)
        self.assertEqual(cost['line_breaks'],2)
        self.assertEqual(cost['key_choices'],4)
        self.assertEqual(cost['ratings'],7)
        self.assertEqual(cost['defaults'],2)
        for bad in ([7], [0,175], [False], [0,-1], [0]*7):
            with self.assertRaises(ValueError):
                f.tape(f.START+[bad],[1,1,1])
        for n in (1,33):
            with self.assertRaises(ValueError):
                f.tape((f.START+[[0]]*31)[:n],[1]*n)

    def test_d01_rejection(self):
        program,_,_ = f.compiled(f.wire(f.INSTALLED))
        for node in (['write',0,0],['compare',999,0],['select',0,0,0],['gather',0,[1]*16385]):
            bad = copy.deepcopy(program)
            bad['nodes'].append(node)
            with self.assertRaises(ValueError):
                f.program(f.wire(bad))
        with self.assertRaises(ValueError):
            p,_ = f.program(f.wire(dict(initial=[], nodes=[['input'],['gather',0,[1]]],out=1)))
            f.execute(p,[[1]])

    def test_count(self):
        from prefill import visibility
        self.assertEqual(v.count(),visibility.count())
        self.assertTrue(7**33 < 2*v.count()['functions'] <= 7**34)


if __name__=='__main__':
    unittest.main()
