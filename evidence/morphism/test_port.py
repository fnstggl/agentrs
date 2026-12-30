import unittest
from lab.patch_port import abstract,wrong,instantiate


class Test(unittest.TestCase):
    def test_remap(self):
        a=[['state',0,3,2,1,2,0,3,'end'],['edge',3,1,6,'end'],['edge',6,3,0,'end']]
        b=[['state',4,2,1,2,1,2,2,'end'],['edge',5,2,8,'end'],['edge',8,1,4,'end']]
        c=abstract(6,a)
        self.assertEqual(abstract(8,b),c)
        self.assertEqual(len(c),9)
        self.assertNotEqual(wrong(c),c)
        base=dict(graph=[[0]*4 for _ in range(8)],labels=[0]*8)
        self.assertEqual(instantiate(base,c,b)[-1],[2,4,2,2])
        b[-1][3]=5
        self.assertNotEqual(abstract(8,b),c)
        with self.assertRaises(ValueError):
            instantiate(base,c,b)

    def test_empty(self):
        c=abstract(0,[])
        self.assertEqual(wrong(c),c)
        self.assertEqual(c,bytes(9))


if __name__=='__main__':
    unittest.main()
