"""Packet corruption, tie and assignment tests."""
from copy import deepcopy
import json
import unittest
if __package__:
    from . import reuse_audit as a
else:
    import reuse_audit as a


class Reuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.messages,_=a.packages()
        cls.fit=a.records('recipient-fit')
        cls.orders=a.records('recipient-orders')

    def test_strict(self):
        key=389700,'Keep'
        tape=self.orders[key]
        model=self.fit[key]
        message=self.messages[key]['learned']
        base=a.decode(model['arms']['none'])[0]
        early=a.decode(model['early'])[0]
        _,accepted,tie=a.compare(tape,model,'learned-intact',message,base,early)
        self.assertTrue(tie and not accepted)
        altered=deepcopy(model)
        altered['selection']['learned-intact']['adopt']=True
        with self.assertRaisesRegex(ValueError,'strict'):
            a.compare(tape,altered,'learned-intact',message,base,early)

    def test_only_payload(self):
        key=389700,'Reserve'
        arm=self.fit[key]['arms']['learned-intact-always']
        data=json.loads(arm['raw'])
        data['nodes'].append(['constant',1])
        with self.assertRaisesRegex(ValueError,'outside role'):
            a.extract(a.r.canonical(data).decode())
        source=self.messages[key]['learned']
        t=self.orders[key]
        self.assertEqual(a.infer(source,t['binding'],t['y'])[0],'fill')
        with self.assertRaisesRegex(ValueError,'packet'):
            a.infer(source+b'\x00',t['binding'],t['y'])
        with self.assertRaisesRegex(ValueError,'packet'):
            a.infer(b'\xff'+source[1:],t['binding'],t['y'])

    def test_rotation(self):
        for k in ('Route','Fill'):
            source=self.messages[389700,k]['deep']
            other=self.messages[389701,k]['deep']
            outputs=a.variants(source,other)
            width=len(source)//24
            self.assertEqual(outputs['rotate'],source[7*width:]+source[:7*width])
            self.assertEqual(outputs['restored'],source)
            self.assertEqual(outputs['unrelated'],other)

    def test_binding_and_flip(self):
        key=389701,'Fill'
        t=self.orders[key]
        binding=t['binding']
        packet=self.messages[key]['first']
        direct=a.infer(packet,binding,t['y'])
        alt=a.infer(packet,binding,[[1-v for v in w] for w in t['y']])
        self.assertEqual(direct,alt)
        self.assertEqual(direct[0],'reserve')
        for i,role in enumerate(binding):
            self.assertEqual(direct[1][role-1],tuple(packet[2*i:2*i+2]))
        self.assertEqual(a.law_coverage(t,self.fit[key])['two_token_collision'],1)


if __name__=='__main__':
    unittest.main()
