import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from . import market,host,bid,model,buyer,pooled,tutor


class Policy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tutor.configure()
        cls.h=793721
        cls.a,cls.p,_=host.public(cls.h)
        cls.plan=buyer.fixed(cls.a,host.words(cls.h,'coded',7,4))
        cls.nets={k:tutor.new(7123,k)[0] for k in bid.LEARNED}
        cls.material,cls.flip=host.group(cls.h)['dose']

    def session(self,k):
        a,f=host.group(self.h)[k]
        return [[w,host.read(a,f,w)] for w in self.a]

    def test_unchanged_opening(self):
        x,y=self.session('dose'),self.session('recovery')
        self.assertEqual(x,y)
        self.assertNotEqual(self.material,host.group(self.h)['recovery'][0])
        def choose(k,rows):
            return bid.decide(k,rows,self.a,self.p,self.plan,self.nets)
        blind=[choose('blind',self.session(k)) for k in host.KINDS]
        for key in ('question','menu','bank','expected','inputs'):
            self.assertEqual(len({buyer.sha(v[key]) for v in blind}),1)
        decisions=[choose(k,x) for k in ('direct','plan','credit','shifted','zero')]
        self.assertEqual(len({d['bank'] for d in decisions}),1)
        self.assertEqual(len({d['menu'] for d in decisions[1:]}),1)
        bank,p,_=bid.materials(x)
        for d in decisions:
            y=model.predict(bank,[d['question']])[:,0]
            np.testing.assert_allclose(d['expected'],np.bincount(y,weights=p,minlength=33),atol=1e-12)
            if 'common' in d:
                self.assertGreaterEqual(d['final']['score']+1e-6,d['common']['score'])

    def test_fixed(self):
        words=[bid.fixed('coverage',i,self.a,self.p,self.plan) for i in range(8,16)]
        self.assertEqual(sorted(sum(words[:6],[])),list(range(192)))
        self.assertEqual(self.a,[bid.fixed('replay',i,self.a,self.p,self.plan) for i in range(8,16)])

    def test_resume(self):
        b='passive'
        h,k=self.h,'dose'
        def ask(q):
            return host.read(self.material,self.flip,q)
        with TemporaryDirectory() as t,patch.object(market,'TMP',Path(t)):
            from work.route import commit_once,canonical
            z=market.opening(h,k,b,self.nets,{},ask)
            p=market.filepath(h,k,b,16)
            commit_once(p,canonical(z))
            a,c=pooled.solve(z['paid'])
            self.assertEqual(a,market.fit(h,k,z['paid'])['raw']['pooled'])
            self.assertEqual(c,market.fit(h,k,z['paid'])['solver'])
            self.assertEqual(market.process_fit(h,k,'coverage',z['paid']),z['lock'])
            d=market.late(h,k,b,z,ask)
            commit_once(market.filepath(h,k,b,32),canonical(d))
            self.assertEqual((z,d),market.read(h,k,b))
            self.assertEqual(p.read_bytes(),canonical(z))


if __name__=='__main__':
    unittest.main()
