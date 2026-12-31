"""Program and apparatus challenges on synthetic inputs or altered diagnostics."""
import gzip,json,unittest
import numpy as np
if __package__:
    from . import read_binding as R
else:
    import read_binding as R


class TestBinding(unittest.TestCase):
    def test_all_labels(self):
        x=np.random.default_rng(14270846).integers(224,size=(40,23))
        layout=np.arange(28).reshape(4,7).tolist()
        for mode in (2,3):
            s=[mode,0,layout]
            orig,_,p=R.program(s)
            sham,_,q=R.program(s,'sham')
            cut,_,r=R.program(s,'removed')
            self.assertEqual(len({u['sha']for u in (orig,sham,cut)}),3)
            self.assertEqual(R.play(p,x).tolist(),R.play(q,x).tolist())
            self.assertEqual(R.play(r,x).tolist(),R.W.clean(R.W.D01,x).tolist())
            self.assertFalse(np.array_equal(R.play(r,x),R.play(q,x)))
            for u in (sham,cut):
                self.assertEqual([orig[k]for k in ('nodes','charge','bytes','cells')],
                                 [u[k]for k in ('nodes','charge','bytes','cells')])

    def test_rebind(self):
        s=[3,0,np.arange(28).reshape(4,7).tolist()]
        self.assertEqual(R.packet(s,'intact'),bytes(range(7)))
        self.assertEqual(R.bind(s,R.packet(s,'intact')),
                         [3,0,[[0,1,2,3,4,12,13],[5,6,7,8,9,10,11],list(range(14,21)),list(range(21,28))]])
        for faulty in (bytes(7),bytes(range(6)),bytes(range(26,33))):
            with self.assertRaises(ValueError):
                R.bind(s,faulty)
        self.assertEqual(R.bind(s,b''),s)
        self.assertEqual(R.bind(s,bytes([255]*7)),s)

    def test_reference_constraint(self):
        s=[3,0,np.arange(28).reshape(4,7).tolist()]
        for rule in ('misleading','wrong'):
            self.assertNotIn(0,R.packet(s,rule))
            valid=R.packet(s,rule,True)
            self.assertEqual(valid[0],0)
            self.assertEqual(len(set(valid)),7)
        self.assertEqual(R.packet([1,12,[]],'intact',True),bytes([255]*7))

    def test_guard(self):
        cases=json.loads(gzip.decompress((R.ROOT/'plausible.json.gz').read_bytes()))
        for row in cases:
            a=row['arms']['guard-misleading']
            msg=bytes.fromhex(a['message'])
            t=row['tape']
            predicted=[]
            for s in a['work']['options']:
                outputs=[R.W.scalar(s,v)for v in t['x']]
                wrong=[sum(int(i!=j)for i,j in zip(x,y))for x,y in zip(outputs,t['y'])]
                held=sum(wrong[10:])
                predicted.append(36-held if sum(wrong[:10])>30 else held)
            self.assertEqual(predicted,a['work']['losses'])
            self.assertEqual(predicted[1]+2<=predicted[0],a['work']['install'])
            installed,record=R.evidence(t,row['short'],row['full'],msg,True)
            self.assertEqual(installed,a['body']['s'])
            self.assertEqual(record,a['work'])

    def test_recipient(self):
        raw=json.loads(gzip.decompress((R.ROOT/'reuse.json.gz').read_bytes()))[3]
        g,k=raw['g'],raw['k']
        s,sign=R.receiver(g,k)
        t=raw['tape']
        for change in [dict(t,moves=300),dict(t,events=t['events'][::-1])]:
            with self.assertRaises(ValueError):
                R.arrivals(change,g,s,sign)
        with self.assertRaises(ValueError):
            R.arrivals(t,g,s,1-sign)
        with self.assertRaises(ValueError):
            R.local(raw['short'],t,16)
        arm=raw['arms']['guard']
        test=arm['score']
        path,first,_,_=R.outputs(arm['body'],t,R.W.goals(g))
        _,truth,_=R.W.targets(g,s,sign)
        with self.assertRaises(ValueError):
            R.score(t,arm['body'],arm['charge'],16,path,first,truth,dict(test,head=test['head']^1))

    def test_malformed_artifact(self):
        x=dict(x=R.W.OPEN)
        goals=R.W.goals(475928819)
        b,_,_=R.program([1,1,[]])
        for wrong in (dict(b,raw=b['raw']+' '),dict(b,charge=0),dict(b,s=R.W.D01)):
            with self.assertRaises(ValueError):
                R.outputs(wrong,x,goals)


if __name__=='__main__':
    unittest.main()
