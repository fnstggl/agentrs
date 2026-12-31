"""Fixtures for the boundary between supplied scores and the search."""
import unittest
import numpy as np
if __package__:
    from . import proposals_check as pc
else:
    import proposals_check as pc


class ProposalInput(unittest.TestCase):
    def test_zero_score(self):
        words=pc.OPEN+[[0,9,6,154]]*14
        y=[1,1]+[2]*14
        pair=(np.zeros((21,21)),np.zeros((21,21)))
        control=pc.replay(words,y,'random')
        supplied=pc.replay(words,y,'learned',pair)
        pc.same(control[:2],supplied[:2],'zeroed scores')
        for a,b in zip(control[2],supplied[2],strict=True):
            np.testing.assert_array_equal(a,b)

    def test_effect(self):
        x=pc.OPEN+[[0,9,6,154]]*14
        y=[1,1]+[2]*14
        empty=np.zeros((21,21))
        linked=np.where(np.equal.outer(np.arange(21)%7,np.arange(21)%7),10.,-10.)
        _,first,pool=pc.replay(x,y,'learned',(linked,linked))
        _,null,_=pc.replay(x,y,'learned',(empty,empty))
        self.assertNotEqual(first['history'][0]['rounds'][0]['choices'],
                            null['history'][0]['rounds'][0]['choices'])
        self.assertEqual(first['prefix'],null['prefix'])
        w,r,loss=pool[:3]
        np.testing.assert_array_equal(loss,28*(w[:,0]!=r[:,0]))


if __name__=='__main__':
    unittest.main()
