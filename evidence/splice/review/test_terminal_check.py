"""Synthetic checks for the independent sparse-bit reader."""
import unittest
if __package__:
    from . import terminal_check as t
else:
    import terminal_check as t


class TestReader(unittest.TestCase):
    def test_shortest_overwriting(self):
        rows=[((0,),0),((1,),0),((0,2),0),((1,2),1),((1,0),0),((1,0,2),0)]
        expected=((0,),(1,),(2,))
        self.assertEqual(t.witness(rows),expected)
        self.assertEqual(t.witness(list(reversed(rows))),expected)
        self.assertIsNone(t.witness(rows[:3]))

    def test_implicit_padding_and_readout(self):
        table=[3*(i%3)+j for i in range(9) for j in range(3)]
        for j in range(3):
            self.assertEqual(t.step(table,[j]),t.step(table,[0,j]))
        self.assertEqual(t.majority([0,0,1],[0,1,1])[:3],[0,1,1])
        self.assertEqual(t.majority([0,0],[1,0])[:2],[0,0])
        self.assertEqual(t.floor([0,0,0,1,1],[1,1,0,1,0]),2)

    def test_cycle_count(self):
        # Starting with a fixed 0-cycle, 1 and 2 may map each state
        # arbitrarily. A primitive readout distinguishes all rotations.
        decoders=[]
        for b in t.product((0,1),repeat=4):
            rotation=[b[i:]+b[:i] for i in range(4)]
            if len(set(rotation))==4:
                decoders.append(b)
        self.assertEqual(len(decoders),12)
        self.assertTrue(2**19<len(decoders)*4**8<=2**20)


if __name__=="__main__":
    unittest.main()
