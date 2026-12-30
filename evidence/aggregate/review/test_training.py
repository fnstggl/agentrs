"""Synthetic interventions on aggregate feedback. No assessment records."""
from random import Random
import unittest
from unittest.mock import patch
import numpy as np
import torch
from aggregate import train

if __package__:
    from . import training as audit
else:
    import training as audit


def dummy():
    r = Random(419932)
    def word():
        return tuple(r.randrange(4096) for _ in range(4))
    history = [(0,)*4,(4095,)*4,(0,0,0,1365),(0,0,4095,1365)]+[word() for _ in range(28)]
    # Hand-built integer readings exercise contradictory final flags.
    values = np.array([[0,8,1,3]+[r.randrange(7)+1 for _ in range(28)] for _ in range(20)],float)
    goals = [word() for _ in range(6)]
    replies = np.array([[i%9 for _ in goals] for i in range(20)],float)
    return history,goals,values,replies


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_information_boundary(self):
        q,goals,y,target = dummy()
        net = audit.model.init('live')
        calls = []
        def spy(network, history, counts, new):
            self.assertEqual(history,q[:len(history)])
            self.assertEqual(new,goals)
            np.testing.assert_array_equal(counts,y[:,:len(history)])
            prediction = audit.model.predict(network,history,counts,new)
            calls.append(prediction)
            return prediction
        with torch.no_grad(), patch.object(train,'predict',spy):
            real = train.objective(net,(q,goals,y,target))
            shifted = train.objective(net,(q,goals,y,target),shuffle=True)
            changed = train.objective(net,(q,goals,y,target*0))
        for j in (0,1):
            self.assertTrue(torch.equal(calls[j],calls[j+2]) and torch.equal(calls[j],calls[j+4]))
            expected = torch.tensor(np.vstack((target[10:],target[:10])),dtype=torch.float32)
            self.assertEqual(float(shifted[j]),float((calls[j]-expected).square().mean()))
        self.assertFalse(torch.equal(real,changed))

    def test_shared_update(self):
        q,goals,y,_ = dummy()
        _,p,_ = audit.precondition(q,y)
        self.assertTrue((p[:,2]==1).all())
        net = audit.model.init('single')
        with torch.no_grad():
            old = audit.model.predict(net,q,y,goals)
            net.step.weight.fill_(123.)
            net.step.bias.fill_(-12.)
            self.assertTrue(torch.equal(old,audit.model.predict(net,q,y,goals)))

    def test_gradients(self):
        q,goals,y,target = dummy()
        for mode in audit.MODES:
            net = audit.model.init(mode)
            actual = train.objective(net,(q,goals,y,target),shuffle=mode=='shuffled')
            actual.mean().backward()
            expected = np.concatenate([target[10:],target[:10]]) if mode=='shuffled' else target
            explicit = {k:v.detach().numpy().astype(float) for k,v in net.named_parameters()}
            def loss(parameters):
                return np.array([np.mean(np.square(audit.numerical(net,q[:n],y[:,:n],goals,
                                                                   parameters)-expected)) for n in (16,32)])
            audit.close(loss(explicit),actual.detach().numpy(),'loss',tol=3e-5)
            rng = np.random.default_rng(12029)
            for name, param in net.named_parameters():
                if name.startswith('step.') and mode=='single':
                    self.assertIsNone(param.grad)
                    continue
                delta = rng.normal(size=explicit[name].shape)
                delta /= np.linalg.norm(delta)
                eps = 1e-4
                plus = loss({**explicit,name: explicit[name] + eps*delta})
                minus = loss({**explicit,name: explicit[name] - eps*delta})
                slope = float((plus-minus).mean()/(2*eps))
                observed = float((param.grad.numpy()*delta).sum())
                self.assertAlmostEqual(slope,observed,delta=3e-5)
                if name=='logit.bias':
                    self.assertAlmostEqual(slope,0,delta=1e-8)

    def test_store_timing(self):
        # Enable writes the current source. A missing reveal does not clear memory.
        words = [(7,), (7,0,4), (7,6,4), (4,)]
        out = [audit.flags([w])[2][0,0] for w in words]
        self.assertEqual(out,[1,1,0,0])


if __name__=='__main__':
    unittest.main()
