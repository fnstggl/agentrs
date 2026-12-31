"""Conditional release, state, charge and sign-bound challenges."""
import copy
import gzip
import itertools
import json
import unittest

import numpy as np
if __package__:
    from .read import targets
    from .read_late import histories,decision,ceiling,orbit
    from .read_service import receipt,transition
    from .read_world import archive,HERE,world
else:
    from read import targets
    from read_late import histories,decision,ceiling,orbit
    from read_service import receipt,transition
    from read_world import archive,HERE,world


class Timing(unittest.TestCase):
    def test_ceiling(self):
        # Search every three-position level vector directly. Each alternative
        # can use the sign it likes, but must use it at every tick.
        v=np.array([[0,1,2],[7,6,5],[7,6,2],[4,2,3]])
        best=0
        for a in itertools.product(range(8),repeat=3):
            h=np.minimum((v!=a).sum(1),(7-v!=a).sum(1))
            best=max(best,int(v.size-h.sum()))
        self.assertEqual(ceiling(v),best)
        self.assertEqual(ceiling(v[:2]),6)
        self.assertEqual(len(orbit([[4]])),7)
        self.assertEqual(len(orbit([[1]])),8)

    def test_cache_and_byte_lock(self):
        t=archive(HERE,'buy-cover')[3]
        item=archive(HERE,'service')[3]['arms']['increment']
        s,pol=world(t['g'],t['k'])
        stream,answer,_=targets(t['g'],s,pol)
        prior,_=transition('increment',t['x'][:16],t['y'][:16],{},item['16'])
        sample=item['20']
        x,y=t['x'][:20],t['y'][:20]
        transition('increment',x,y,prior,sample)
        for key in ('old','bytes','checked','action'):
            wrong=copy.deepcopy(sample)
            wrong['work'][key]=None
            with self.assertRaises(ValueError):
                transition('increment',x,y,prior,wrong)
        wrong=copy.deepcopy(prior)
        wrong['err'][0]+=1
        with self.assertRaises(ValueError):
            transition('increment',x,y,wrong,sample)
        first=item['16']
        for section,key in (('body','raw'),('score','head'),('score','prefix'),('cumulative','cpu')):
            wrong=copy.deepcopy(first)
            wrong[section][key]='x' if key in ('raw','prefix')else wrong[section][key]+1
            with self.assertRaises(ValueError):
                receipt(wrong,x[:16],y[:16],stream,answer,True,[])

    def test_periodic_and_acceptance(self):
        p=json.loads(gzip.decompress((HERE/'late.json.gz').read_bytes()))[4]
        truth=world(p['g'],p['k'])
        t=histories(p,*truth)['real']
        old=p['arms']['start']['body']['s']
        changed=copy.deepcopy(p['arms']['reopen'])
        changed['work']['retained']=not changed['work']['retained']
        with self.assertRaises(ValueError):
            decision(changed,'reopen',t['x'],t['y'],old)
        t['y'][24][1]^=1
        with self.assertRaises(ValueError):
            histories(p,*truth)


if __name__=='__main__':
    unittest.main()
