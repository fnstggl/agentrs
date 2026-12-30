"""Interrupted and restored training must match a continuous optimizer trajectory."""
from unittest import TestCase
from random import Random
import torch
from .course import initialize,advance,pack,load,modelhash,batch,TOTAL


class Resume(TestCase):
    def test_continuation(self):
        torch.set_num_threads(1)
        order=list(range(TOTAL))
        Random(1763).shuffle(order)
        data=[tuple(torch.from_numpy(x) for x in batch(i)[0]) for i in order[:7]]
        live,opt=initialize()
        log=[advance(live,opt,x,False) for x in data[:3]]
        copy,other=initialize()
        self.assertEqual(log,load(pack(live,opt,log),copy,other))
        self.assertEqual(modelhash(live),modelhash(copy))
        for x in data[3:]:
            self.assertEqual(advance(live,opt,x,False),advance(copy,other,x,False))
            self.assertEqual(modelhash(live),modelhash(copy))
        self.assertEqual(opt.state_dict()['param_groups'],other.state_dict()['param_groups'])
        for key,slots in opt.state_dict()['state'].items():
            for k,value in slots.items():
                self.assertTrue(torch.equal(value,other.state_dict()['state'][key][k]))
