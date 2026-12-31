"""Defects that would evade some end-to-end tests of installation behavior."""
import copy
import unittest
if __package__:
    from . import setting as s, setting_proof as proof, joint_policy as policy
else:
    import setting as s, setting_proof as proof, joint_policy as policy


def standin():
    # Independent 16-cell transition circuit with a token contribution
    # table per cell. Used for negative fixtures only.
    nodes=[['input'],['constant',1],['constant',0]]
    total=2
    allows=s.table(False,(9,6,6,9,6))+[s.UNIVERSE]
    for i in range(16):
        place=int(f'{i:04b}'[::-1],2)
        n=len(nodes)
        nodes.extend([['read',i],['gather',0,[(a>>place)&1 for a in allows]],
                      ['compare',n,1],['select',n+2,n+1,2],['write',i,n+3],['combine',n,total]])
        total=n+5
    nodes.append(['gather',total,[0]+[1]*16])
    return dict(nodes=nodes,out=len(nodes)-1,initial=[1]*16)


class Proof(unittest.TestCase):
    def test_paths(self):
        def prove(p):
            return proof.prove(s.canonical(p).decode(),False,(9,6,6,9,6))
        base=standin()
        prove(base)
        for mutation in ('update','terminal','mix','address'):
            p=copy.deepcopy(base)
            if mutation=='update':
                p['nodes'][4][-1][88]^=1
            if mutation=='terminal':
                p['nodes'][-1][-1][7]=0
            if mutation=='mix':
                p['nodes'][9][1]=0
            if mutation=='address':
                p['nodes'][4][-1][13+1]^=1
            self.assertRaises(ValueError,prove,p)

    def test_structural_prior(self):
        designs=policy.designs([[],[0,1],[3,4],[9,14,16]])
        p,b,_=policy.exact(designs[:2],[0,1])
        self.assertAlmostEqual(sum(p),1)
        self.assertLess(max(abs(p-policy.MULTIPLICITY/5120)),1e-12)
        self.assertTrue((b[:,0]>b[:,1]).all())
        v=policy.exact(designs,[0,1,0,1])[0]
        self.assertLess(v[1],p[1])
        self.assertGreater(v[2],p[2])


if __name__=='__main__':
    unittest.main()
