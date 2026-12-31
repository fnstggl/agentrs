"""Adversarial transfer checks on synthetic role interfaces and deployment graphs."""
import unittest

if __package__:
    from . import reuse_check as replay
else:
    import reuse_check as replay

t = replay.transport
f = replay.f


class Fragment(unittest.TestCase):
    def test_boundary(self):
        model = [0,[1]*21,[0]*21]
        model[2][0] = (1<<13)+1+(1<<14)
        model[2][1] = 1<<15
        model[2][6] = 2
        model[2][7] = 4
        _,raw,_,_ = replay.selected.freeze(model,f.START)
        payload = t.ast_payload(raw)
        self.assertEqual(payload,b'\x01\x60'+bytes(10)+b'\x02\x40')
        m = replay.transmissions(payload)
        self.assertEqual(m['wrong'][:2],b'\x03\x40')
        self.assertEqual(m['restored'],payload)
        self.assertEqual(t.rotate(t.rotate(payload,13),1),payload)

    def test_reject(self):
        for bad in (b'\x00\x40',b'\x00\x80'):
            with self.assertRaises(ValueError):
                t.import_rows(bad+bytes(12),list(range(14)),list(range(7)))
        with self.assertRaises(ValueError):
            t.import_rows(bytes(14),[0]*14,list(range(7)))
        with self.assertRaises(ValueError):
            t.import_rows(bytes(13),list(range(14)),list(range(7)))

    def test_equal_and_worse(self):
        base = [0,[0]*21,[0]*21]
        roles = [list(range(14)),list(range(7))]
        x = f.START+[[0,9,0,156]]
        # The tested reader 2 would worsen. Reader 3 has no test and ties.
        p = bytes(4)+b'\x01\x40\x02\x00'+bytes(6)
        bound,stats,_ = t.bind(base,False,p,roles,x,[1,1,0])
        self.assertEqual(stats['checks'][2:4],[[0,2,False],[0,0,True]])
        self.assertEqual(bound[2][2:4],[0,2])
        self.assertEqual(t.bind(base,True,p,roles,x,[1,1,0])[0],base)
        self.assertEqual(t.bind(base,False,p,roles,x,[1,1,2])[1]['checks'][2],[2,0,True])

    def test_matching_roles(self):
        for g in range(22210,22215):
            wm,rm = t.interface(g)
            for k,(donor,flag) in f.source(g).items():
                recipient,rev = t.recipient(g,k,True)
                self.assertNotEqual(rev,flag)
                if donor[0]=='flat':
                    self.assertEqual(recipient[0],'flat')
                    if donor[1]:
                        self.assertNotEqual(recipient[1],donor[1])
                else:
                    self.assertEqual([recipient[2][i] for i in wm[:14]],donor[2][:14])
                    self.assertEqual([recipient[3][j] for j in rm[:7]],donor[3][:7])


if __name__=='__main__':
    unittest.main()
