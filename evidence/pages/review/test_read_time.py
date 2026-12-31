"""Conditional release, state, charge and sign-bound challenges."""
import copy
import gzip
import itertools
import json
import unittest

import numpy as np
if __package__:
    from .read_world import targets,clean
    from .read_late import histories,decision,ceiling
    from .read_service import receipt,transition
    from .read_world import archive,HERE,world
else:
    from read_world import targets,clean
    from read_late import histories,decision,ceiling
    from read_service import receipt,transition
    from read_world import archive,HERE,world


class Timing(unittest.TestCase):
    def test_ceiling(self):
        # Exhaustively optimize a common vector and independently chosen
        # polarities, checking both regimes of the pair bound.
        bank=np.array(list(itertools.product(range(2),repeat=4)))
        for a,b in itertools.product(bank,repeat=2):
            v=np.stack([a,b])
            errors=(bank[:,None,:]!=v).sum(2)
            optimum=8-int(np.minimum(errors,4-errors).sum(1).min())
            self.assertEqual(ceiling(a,b),optimum)

    def test_hidden_mode(self):
        # All sequences of six abstract group names with fixed heights,
        # including the repeated style pair. Within-group labels are arbitrary.
        groups=np.array(list(itertools.product(range(4),repeat=6)))
        words=groups*56+[0,7,0,7,0,7]
        def raw(m,x):
            return clean([m,0,[list(range(j,j+7)) for j in range(0,28,7)]],x)
        np.testing.assert_array_equal(raw(2,words),raw(3,words))
        cases=np.array([[5,8*j+2,3,0,0,8*j+6]for j in range(1,28)])
        diff=np.count_nonzero(raw(2,cases)!=raw(3,cases),axis=1)
        self.assertEqual(diff.tolist(),[0]*6+[3]*21)

    def test_cache_and_byte_lock(self):
        t=archive(HERE,'buy-rival')[3]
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

    def test_alternating_and_acceptance(self):
        p=json.loads(gzip.decompress((HERE/'late.json.gz').read_bytes()))[4]
        truth=world(p['g'],p['k'])
        t=histories(p,*truth)['real']
        with self.assertRaises(ValueError):
            histories(p,*truth,focused=True)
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
