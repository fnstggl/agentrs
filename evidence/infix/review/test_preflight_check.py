"""Arithmetic, binding and adverse framing fixtures."""
import unittest
if __package__:
    from . import preflight_check as q
else:
    import preflight_check as q


class Review(unittest.TestCase):
    def test_association(self):
        keys = list(range(21))
        x = [[4,q.keycode(k,3),q.keycode(k,2)] for k in (3,10,17)]
        x.append([1,q.keycode(0,2),q.keycode(15,6)])
        for style,expected in [('immediate',[0,0,0,6]),('priority',[0,0,0,1]),
                               ('pending',[3,0,0,1])]:
            self.assertEqual(q.execute([style,keys],x)[0],expected)

    def test_codes(self):
        values = [q.combine(j,1,5) for j in range(7)]
        self.assertEqual(values,q.SIGNATURE)
        self.assertEqual(sorted(values),list(range(7)))
        self.assertEqual(q.head([1,5],[1,1]),(False,[4,4]))
        self.assertEqual(q.head([1,5],[5,1]),(True,[8,0]))
        self.assertEqual(q.collision([2,2,2],[0,0,6]),[0,2,2])
        self.assertIsNone(q.collision([2,2,3],[0,0,6]))

    def test_reject(self):
        for bad in ([True],[7],[1,6],[1,154],[0]+[7]*13):
            with self.assertRaises(ValueError):
                q.verify_word(bad)
        with self.assertRaises(ValueError):
            q.graph(['priority',[0]*21])
        with self.assertRaises(ValueError):
            q.verify_word([1]+[7]*6,6)
        corrupted = dict(initial=[0],nodes=[['input'],['gather',0,[0]]],out=1)
        with self.assertRaisesRegex(ValueError,'lookup bounds'):
            q.machine(corrupted,[[3]])


if __name__=='__main__':
    unittest.main()
