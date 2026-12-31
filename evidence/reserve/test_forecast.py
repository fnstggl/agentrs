import unittest
import numpy as np
import torch
from .features import counts,lesson
from .network import Forecast,loss
from .practice import example


class ForecastTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(81)
        self.rows = [example(91,i) for i in range(3)]

    def test_signal(self):
        xx,yy = map(np.asarray,zip(*self.rows))
        y = yy[:,:16]
        x = xx[:,:16]
        full,pairs,truth = lesson(self.rows)
        np.testing.assert_array_equal(full,counts(x,1-y,14))
        shifted = yy.copy()
        shifted[:,16:,3] ^= 1
        other,new,label = lesson(list(zip(xx,shifted)))
        np.testing.assert_array_equal(other,full)
        np.testing.assert_array_equal(new,pairs)
        np.testing.assert_array_equal(label,1-truth)
        net = Forecast().eval()
        z = net(torch.tensor(full))
        single = counts(x[:1],y[:1],14)
        torch.testing.assert_close(net(torch.tensor(single)),z[:1])
        rng = np.random.default_rng(173)
        p = rng.permutation(14)
        transformed = counts(np.r_[0,p+1][x],y,14)
        np.testing.assert_array_equal(full,transformed[:,p][:,:,p])
        torch.testing.assert_close(net(torch.tensor(transformed))[:,p][:,:,p],z)
        for a,b in ((x.copy(),y.copy()),):
            a[:,1,0],a[:,1,12] = 0,1
            b[:,1,0],b[:,1,12] = y[:,1,12],y[:,1,0]
            np.testing.assert_array_equal(counts(a,b,14),full)

    def test_derivative(self):
        net = Forecast().double()
        x,p,y = map(torch.from_numpy,lesson(self.rows))
        data = x.double(),p,y.double()
        value = loss(net,data,2)
        value.backward()
        w = net.update.weight
        i = int(w.grad.abs().argmax())
        analytic = w.grad.view(-1)[i].item()
        eps = 1.e-6
        self.assertGreater(abs(analytic),1.e-6)
        with torch.no_grad():
            init = w.view(-1)[i].item()
            w.view(-1)[i] = init+eps
            plus = loss(net,data,2)
            w.view(-1)[i] = init-eps
            minus = loss(net,data,2)
        self.assertAlmostEqual(float((plus-minus)/(2*eps)),analytic,places=7)
