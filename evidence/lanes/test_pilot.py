import unittest
from . import inspect_fit,pilot,host,local,equivalence,buyer


class Test(unittest.TestCase):
    def test_coding(self):
        h=21467
        tests=host.stream(h,'goals',512,4)+host.stream(h,'ties',512,4,True)
        self.assertEqual(len({buyer.sha(q[-2:]) for q in tests}),1024)
        for k in ('memory','recode'):
            rule,flip=host.draw(h)[k]
            session=host.public(h)
            probes=session[0]+session[2]+session[3]
            paid=[[*q,host.answer(rule,flip,q)] for q in probes]
            vm=pilot.build(local.ORIGINAL)
            both={str(n):pilot.fit(paid[:n]) for n in (16,32)}
            cap=dict(graphs=dict(start=local.ORIGINAL,unprotected=None),
                     exports=dict(start=pilot.digest(vm.dump().encode()),unprotected=None),
                     structural=dict(complete=False))
            run=dict(paid=paid,cap={'16':cap,'32':cap},functional=both,
                revision=dict(selected=None),scores={})
            pilot.judge({'mock':run},rule,flip,tests)
            s=run['scores']['32']
            self.assertEqual(s['reference']['iid'],[512,4096,0])
            self.assertTrue(s['unprotected']['missing'])
            self.assertEqual(s['functional']['head'],flip)
            self.assertEqual(s['start']['exact']['witness'] is None, k=='recode')

    def test_disallow_bad_function(self):
        with self.assertRaises(ValueError):
            inspect_fit.functional_key(dict(table=[0]*256,lag=[]))

    def test_joint(self):
        from .design import rare_twin
        a,b=rare_twin([0,1,2,3])
        blank=[0]*8
        past=[7,6,5,4,3,2,1,0]
        end=past[::-1]
        self.assertEqual(host.answer(a,0,[past,blank]),host.answer(b,0,[past,blank]))
        self.assertEqual(host.answer(a,0,[blank,end]),host.answer(b,0,[blank,end]))
        self.assertNotEqual(host.answer(a,0,[past,end]),host.answer(b,0,[past,end]))


if __name__=='__main__':
    unittest.main()
