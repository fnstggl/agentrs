"""Local synthetic checks of start-site encoding, rotation and recipient behavior."""
import unittest
import numpy as np
if __package__:
    from . import reuse_read as q
else:
    import reuse_read as q


class Transfer(unittest.TestCase):
    def test_packet_is_table_independent(self):
        for j in [[],[1,3,7],[2,4,6],list(range(1,31,2))]:
            a=q.message([j,[[0]*7]*6])
            self.assertEqual(a,q.message([j,[[1]*7]*6]))
            self.assertEqual(len(a),len(j)+1)
            self.assertEqual(j,q.unpack(a))
        for malformed in (b'',bytes([1,0]),bytes([1,31]),bytes([1]),bytes([2,1,2]),
                          bytes([2,2,2]),bytes([2,3,1])):
            with self.assertRaises(ValueError):
                q.unpack(malformed)

    def test_translate_by_start_slot(self):
        # The last start site is 10. Its successor is 0.
        self.assertEqual(q.relations([30]),[(8,10,True)])
        self.assertEqual(q.relations(q.unpack(q.cyclic(bytes([1,30])))),[(0,10,True)])
        for edge in range(1,31):
            original=bytes([1,edge])
            rotated=original
            for _ in range(6):
                rotated=q.cyclic(rotated)
                self.assertEqual(rotated[-1]%2,edge%2)
            self.assertEqual(rotated,original)
        for op in (1,2):
            allpairs=bytes([15]+list(range(op,31,2)))
            self.assertEqual(q.cyclic(allpairs),allpairs)

    def test_same_wiring_new_table(self):
        pattern=np.array([[0,0,0,1,2,s] for s in range(13)])
        table=[[1,1]+[0]*5,[-1,1]+[0]*5]+[[0]*7]*4
        for packet,expected in ((b'\x00',3),(b'\x01\x01',2),(b'\x01\x02',1)):
            graph=q.sequence_read.graph(q.unpack(packet),table)
            decoded=q.sessions(graph['raw'],pattern.tolist())
            independent=q.simulate(q.unpack(packet),table,pattern)
            self.assertTrue(np.array_equal(decoded,independent))
            self.assertEqual(decoded[2],expected)

    def test_harm_integer_boundary(self):
        records=[]
        for delta in (-5,-6,0,5,6):
            records.append({k:dict.fromkeys(q.LABELS,value) for k,value in [
                ('hits',100+delta),('deltas',delta),('eligibility',True),('same_prediction',False)]})
        self.assertEqual(q.summary(records)['intact']['harm_02'],1)


if __name__=='__main__':
    unittest.main()
