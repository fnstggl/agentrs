import unittest
import numpy as np
from lab.graph import Program
from . import host,register as reg,model


class Test(unittest.TestCase):
    def setUp(self):
        self.bank=[host.group(h)[k][0] for h in range(45120,45125) for k in ('dose','recovery')]
        self.words=host.goals(45121)[:40]

    def test_mean(self):
        mass=np.arange(1,11,dtype='d')
        base,lag=reg.features(self.bank,mass)
        target=np.average(model.predict(self.bank,self.words),axis=0,weights=mass)
        table=reg.dense(base,lag)
        q=reg.forecast(table,self.words)
        self.assertLessEqual(abs(target-q).max(),.6)
        vm=Program.load(reg.build(table).dump())
        self.assertEqual([vm.run(w)[-1] for w in self.words],q.tolist())

    def test_exact_sham(self):
        for g in self.bank[:2]:
            a,b=reg.features([g],[1])
            z,_=reg.classical(a,b)
            sham=reg.intervene(z,'sham')
            self.assertEqual(reg.intervene(sham,'sham'),z)
            expected=[host.read(g,0,w) for w in self.words]
            for s in (z,sham):
                vm=Program.load(reg.build(s).dump())
                self.assertEqual(reg.predict(s,self.words).tolist(),expected)
                self.assertEqual([vm.run(q)[-1] for q in self.words],expected)
            clear=reg.intervene(z,'cut')
            self.assertEqual(reg.predict(clear,self.words).tolist(),
                             [host.read(self.bank[0],0,w) for w in self.words])

    def test_no_history(self):
        base,lag=reg.features(self.bank,np.ones(len(self.bank)))
        random,_=reg.classical(base,lag,True)
        clear=reg.intervene(random,'cut')
        q=host.public(45124)[0]
        self.assertEqual(reg.predict(clear,q).tolist(),reg.predict(random,q).tolist())


if __name__=='__main__':
    unittest.main()
