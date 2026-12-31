import unittest
import numpy as np
from .acquire import sequence,INVESTIGATORS
from .host import world,device
from .value import load
from .inquiry import INITIAL,menu,choose,recover
from .port import OPEN,prices


class Investigation(unittest.TestCase):
    def test_causal(self):
        for name in INVESTIGATORS:
            left = sequence(name,device(world(390011,'Reserve')),0)
            right = sequence(name,device(world(390011,'Fill')),0)
            self.assertEqual(left['x'][:3],OPEN+[INITIAL])
            self.assertEqual(left['log'][:3],right['log'][:3])
            self.assertEqual(left['prices']['32'],prices(32))
            if name=='blind':
                self.assertEqual(left['x'],right['x'])
            else:
                self.assertNotEqual(left['log'][3]['work']['features'],
                                    right['log'][3]['work']['features'])
            self.assertEqual(left,sequence(name,device(world(390011,'Reserve')),0))

    def test_prediction(self):
        x = OPEN+[INITIAL]
        y = list(map(device(world(390023,'Fill')),x))
        p,_ = recover(0,'real',12)
        theta = load(0)
        for name in ('one','two','shuffle'):
            a = choose(x,y,24,p,theta,name)
            b = choose(x,[[1-z for z in w]for w in y],24,p,theta,name)
            self.assertEqual(a,b)
            offers,_,_ = menu(x,y,24,p)
            i = int(np.argmax(a[1]['scores'][name]))
            self.assertEqual(a[0],offers[i])
