"""Adverse and synthetic checks of the fragment reader."""
import unittest
import numpy as np
if __package__:
    from . import read_fragment as audit
else:
    import read_fragment as audit


def dynamic(route,load=2):
    return audit.rp.program([-1,[0,load]+[1]*12,[list(route),[1,2,3]],[2,1,1]])


class Fragment(unittest.TestCase):
    def test_packet(self):
        self.assertEqual(len(set(audit.WRITES)),18)
        for v in audit.WRITES:
            opposite=audit.packet("wrong",v,audit.EMPTY,"Hold")
            self.assertIn(opposite,audit.WRITES)
            self.assertTrue(all(a!=b for a,b in zip(v,opposite)))
            self.assertEqual(audit.extract(dynamic(v)),v)
            self.assertEqual(audit.extract(dynamic(v,-2)),v)
            self.assertEqual(audit.packet("restore",v,audit.EMPTY,"Hold"),v)
            self.assertEqual(audit.packet("delete",v,audit.EMPTY,"Hold"),audit.EMPTY)
        blank=audit.extract(audit.rp.program([7,[],[],[]]))
        self.assertEqual(blank,b"\xff"*3)
        self.assertEqual(audit.packet("wrong",blank,v,"Undo"),blank)
        self.assertEqual(audit.packet("mislead",blank,v,"Undo"),v)
        arm=dynamic(v)
        arm["raw"]=dynamic(v,-2)["raw"]
        with self.assertRaisesRegex(ValueError,"sender"):
            audit.extract(arm)

    def test_delayed(self):
        x=np.array([[3,2,1,1]])
        y=np.array([[1,1,-1,-1]])
        for route,z in (([2,3,4],-2),([3,4,0],4)):
            arm=dynamic(route)
            expected=[[0,-4,-2,z]]
            np.testing.assert_array_equal(audit.direct(arm["spec"],x,y),expected)
            np.testing.assert_array_equal(audit.execute(arm["raw"],x,y),expected)
            for i in range(x.shape[1]):
                alt=y.copy()
                alt[:,i:]*=-1
                np.testing.assert_array_equal(audit.execute(arm["raw"],x,alt)[:,:i+1],
                                              np.array(expected)[:,:i+1])

    def test_prior(self):
        odds=[16]+[1]*17
        bank=(np.zeros((18,33)),np.zeros((18,14),int),4,False,np.log(odds),odds)
        self.assertEqual(audit.decide(bank,audit.EMPTY)[1]["index"],0)
        self.assertEqual(audit.decide(bank,audit.WRITES[1])[1]["index"],1)
        forced=(*bank[:3],True,*bank[4:])
        self.assertEqual(audit.decide(forced,audit.WRITES[1])[0]["spec"],[4,[],[],[]])
        for bad in (b'\0\0',b'\0\0\1',b'\0\0\0\0',bytearray(3)):
            with self.assertRaisesRegex(ValueError,"wire"):
                audit.decide(bank,bad)

    def test_shared(self):
        # One loss of .05 among five donor schedules averages to .01.
        values=np.ones((5,8,5,len(audit.ARMS)))
        values[0,0,3,audit.ARMS.index("intact")]=.95
        cell=audit.summaries(values)["Hold"]["intact"]
        self.assertEqual(cell["individual_harms_over_02"],1)
        self.assertEqual(cell["group_harms_over_02"],0)
        self.assertEqual(cell["group_declines"],1)


if __name__=='__main__':
    unittest.main()
