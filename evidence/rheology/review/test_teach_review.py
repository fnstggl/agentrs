"""Adversarial perturbations of the reconstructed training and selection paths."""
from copy import deepcopy
import unittest

if __package__:
    from . import neural_review as nr
else:
    import neural_review as nr


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=nr.networks(20)
        cls.row=nr.primary()[20,'snap']

    def test_initialization(self):
        t=nr.t
        net,_=t.initial(20,'live')
        actual=t.archive()['live',20,0]['hash']
        self.assertEqual(t.checksum(net.state_dict()),actual)
        changed=deepcopy(net.state_dict())
        changed['event.0.weight'][0,0]+=1
        self.assertNotEqual(t.checksum(changed),actual)

    def test_reject_corruptions(self):
        pairs=[
            (('trace',0,'choice'),-1,'buyer ranking'),
            (('trace',0,'posterior'),'bad','pre-outcome weight digest'),
            (('trace',0,'pred',0),-1,'forecasts'),
            (('trace',0,'candidate',0,0),1,'component support'),
            (('trace',0,'cost'),1,'proposal meter'),
            (('audit','hash'),'bad','logged replay'),
            (('bill','flat','posterior'),'bad','final weight digest'),
            (('target',),None,'causal target'),
            (('caps','16','dense','shuffle',0),-1,'dense forecast'),
            (('caps','32','outputs','cut',3,0),-1,'head or reconstructed predictions'),
            (('bill','suppress32','input'),'bad','inference conditioning'),
        ]
        for path,replacement,reason in pairs:
            with self.subTest(path=path):
                data=deepcopy(self.row)
                node=data
                for k in path[:-1]:
                    node=node[k]
                node[path[-1]]=replacement
                if path==('target',):
                    # Intervention target changes both the proposed edit and response.
                    reason='causal target|head or reconstructed predictions'
                with self.assertRaisesRegex(ValueError,reason):
                    nr.audit_row(data,self.bundle)


if __name__=='__main__':
    unittest.main()
