"""Small adverse tests on the action input and exact posterior readers."""
import unittest
from copy import deepcopy
import numpy as np
import torch

if __package__:
    from . import ask_read as a, ask_ties as tie
else:
    import ask_read as a, ask_ties as tie


class TestAsk(unittest.TestCase):
    def test_legal_menu(self):
        for j,words in enumerate(a.MENU):
            self.assertEqual(len({tuple(w) for w in words}),16)
            for w in words:
                a.src.legal(w.tolist())
                self.assertEqual(set(w//4)-{8},{j})
            self.assertEqual(words[10].tolist(),[32,j*4+1,j*4+3,j*4+2,33,j*4,j*4+2,j*4+3])

    def test_joint(self):
        state = a.prior.Weights()
        values,p,_ = a.exact(state,0,a.Counter())
        self.assertGreater(values.min(),0.)
        self.assertLess(values.max(),8*np.log(2))
        self.assertTrue(np.allclose(p,.5))
        old = state.lock()
        a.observe(state,0,0,None,[1]*8)
        self.assertNotEqual(state.lock(),old)
        # The stationary unknown-gain conditionals cannot change on anchors.
        self.assertTrue(np.all(state.gains[:,:5]==.25))
        self.assertFalse(np.allclose(a.exact(state,0)[1],p))

    def test_joint_entropy_signature(self):
        s = a.prior.Weights()
        a.observe(s,0,0,None,[1]*8)
        w = tie.weights(s,4)
        result = a.exact(s,4)[0]
        for i in (0,5,13):
            terms = tie.signature(w,i)
            self.assertEqual(sum(terms[0]),sum(w)*3200**8)
            self.assertEqual(sum(terms[1].values()),8*sum(w))
            self.assertAlmostEqual(float(tie.score(terms)),result[i],places=12)

    def test_blind_suffix(self):
        x = np.array(a.src.OPEN+[a.MENU[j,10].tolist() for j in range(4)])
        f = a.geometry(x,a.MENU[4]).astype('f4')
        self.assertEqual(f.shape,(16,16))
        # Artificial fixed network, no control weights needed.
        d = {'0.weight':torch.ones((4,16)), '0.bias':torch.arange(4).float(),
             '2.weight':torch.ones((1,4)), '2.bias':torch.zeros(1)}
        model = d,np.zeros(16,'f4'),np.ones(16,'f4'),None
        opp = np.column_stack((f,np.full((16,24),-14,'f4')))
        np.testing.assert_array_equal(a.network(model,f),a.network(model,opp))

    def test_changed_receipt(self):
        hist = (a.src.OPEN,[[1]*8,[0]*8])
        msg = a.event(hist,10,a.MENU[0,10].tolist(),[.5]*8,dict(values=[1.]*16))
        for field in ('prediction','context','offer','detail'):
            q = deepcopy(msg)
            if field=='prediction':
                q['prediction'][0]=.51
            elif field=='detail':
                q['detail']['values'][0]=.9
            elif field=='context':
                q['context']=a.sha([hist[0],hist[1][::-1]])
            else:
                q['offer']=11
            with self.assertRaises(ValueError):
                a.verify_message(msg,q)


if __name__=='__main__':
    unittest.main()
