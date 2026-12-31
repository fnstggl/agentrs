import unittest
import numpy as np
from . import grade,branch,editor
from .effects import init


def data(seed=0):
    r=np.random.default_rng(seed)
    x=r.integers(1<<30,size=(16,8)).tolist()
    y=r.integers(2,size=(16,8)).tolist()
    if seed:
        for word in y:
            word[0]=y[0][0]
    return x,y


class Editor(unittest.TestCase):
    def test_release(self):
        for seed in (0,1):
            x,y=data(seed)
            for rule in ('live','random','recent','pool','empirical','ridge'):
                a=editor.release(x,y,init(2),rule)
                self.assertEqual(a['spec'][0],5)
                np.testing.assert_array_equal(branch.logit(a['spec'],x)>=0,grade.predict(a['raw'],x))
                self.assertEqual(a['work']['pairs'],1770)

    def test_cut(self):
        x,_=data()
        p=init(11)
        y=data(4)[1]
        orig,cut,sham,restore=[editor.release(x,y,p,'live',edit) for edit in
                               ('intact','cut','sham','intact')]
        self.assertEqual(orig,restore)
        self.assertEqual(len({(z['charge'],z['nodes'],z['cells']) for z in (orig,cut,sham)}),1)
        self.assertNotEqual(orig['sha'],sham['sha'])
        np.testing.assert_array_equal(grade.predict(orig['raw'],x),grade.predict(sham['raw'],x))
        np.testing.assert_array_equal(grade.predict(cut['raw'],x),branch.logit(cut['spec'],x)>=0)
        self.assertFalse(np.array_equal(branch.logit(orig['spec'],x),branch.logit(cut['spec'],x)))

    def test_future(self):
        x,y=data()
        a=editor.online(x,y,init(12))
        y[9][4]^=1
        b=editor.online(x,y,init(12))
        self.assertEqual(a[:7],b[:7])
        self.assertEqual(a[7]['forecast'],b[7]['forecast'])
        self.assertNotEqual(a[7]['brier'],b[7]['brier'])
        self.assertNotEqual(a[8]['state'],b[8]['state'])

    def test_negative(self):
        for terms in [[[1,1,1]],[[2,3,1]]*2,[[2,60,1]],[[2,3,4096]]]:
            with self.assertRaises(ValueError):
                branch.build([5,[0,0,[0]*60,terms,'intact']])
