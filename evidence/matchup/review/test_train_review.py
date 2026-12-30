"""Counterexample and mutation tests. Only practice streams are used."""
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import train_review as r
else:
    import train_review as r
import numpy as np
import torch


def direct(terms,x):
    value = sum(int(q).bit_count() for q in x)
    for i,j,d,s in terms:
        value += s*sum((int(x[k-d])>>i & int(x[k])>>j & 1) for k in range(d,len(x)))
    return value


class Practice(unittest.TestCase):
    def test_simulator(self):
        from matchup.experience import batch
        for h,j in ((0,0),(5,256),(7,499)):
            rules,short,long = r.schedules(h,j)
            a,b,c,d = batch(h,j)
            for expected,tape,actual in ((short,a,b),(long,c,d)):
                np.testing.assert_array_equal(tape,expected)
                bits = r.answers(r.design(tape),rules)
                for k,(g,f) in enumerate(rules):
                    observed = [int(direct(g,x)>=direct(g,y))^f for x,y in tape[k]]
                    np.testing.assert_array_equal(bits[k],observed)
                np.testing.assert_array_equal(bits,actual)

    def test_blind_and_rotation(self):
        from matchup.adapt import context,targets
        from matchup.experience import batch
        x,paid,g,y = batch(4,21)
        args,log = r.batch(4,21,r.Counter())
        n = log["n"]
        teacher = targets(g,y,paid[:,0])
        probes = context(x[:,:n],paid[:,:n])
        for k in range(3):
            np.testing.assert_array_equal(probes[k],args[0][0][k])
            np.testing.assert_array_equal(probes[k],args[1][0][k])
            np.testing.assert_array_equal(teacher[k],args[0][1][k])
            np.testing.assert_array_equal(np.roll(teacher[k],1,axis=0),args[1][1][k])
            np.testing.assert_array_equal(teacher[k],args[2][1][k])
        for kind in (0,1):
            replaced = np.full_like(paid,kind)
            z = r.inputs(r.design(x),replaced,n,True)
            self.assertTrue(all(torch.equal(q,w) for q,w in zip(z,args[2][0])))
        self.assertFalse(torch.equal(args[0][0][0],args[2][0][0]))
        self.assertFalse(torch.equal(args[0][1][0],args[1][1][0]))

    def test_first_adamw_step(self):
        model,opt = r.initialize(0)[0]
        example = r.batch(0,0,r.Counter())[0][0]
        params = list(model.parameters())
        before = [p.detach().clone() for p in params]
        grad = torch.autograd.grad(r.objective(model,*example),params)
        norm = float(torch.sqrt(sum((v.double()**2).sum() for v in grad)))
        _,observed = r.update((model,opt),example)
        self.assertAlmostEqual(norm,observed,places=6)
        for p,start,g in zip(params,before,grad):
            clipped = g*min(1.,1./(norm+1.e-6))
            m = .1*clipped
            v = .001*clipped.square()
            torch.testing.assert_close(m,opt.state[p]["exp_avg"],rtol=1e-6,atol=1e-8)
            torch.testing.assert_close(v,opt.state[p]["exp_avg_sq"],rtol=1e-6,atol=1e-8)
            expected = start*(1-.004*.01)-.004*clipped/(clipped.abs()+1.e-8)
            torch.testing.assert_close(p,expected,rtol=1e-6,atol=1e-7)

    def test_tamper(self):
        original = r.archive(Path("matchup"),0)[0]
        raw,computed = r.segment(0,0,100,None,r.Counter())
        r.check_segment(original,raw,computed)
        for category in ("steps","digests","answers","checkpoint"):
            row = deepcopy(original)
            if category=="steps":
                row["steps"][0][1][0] += 1.e-5
            elif category=="digests":
                row["digests"][2] = row["digests"][0]
            elif category=="answers":
                row["batches"][0]["answers"] = "0"*64
            else:
                row["checkpoint"] = "0"*64
            with self.subTest(category=category), self.assertRaises(ValueError):
                r.check_segment(row,raw,computed)
        with self.assertRaisesRegex(ValueError,"serialized checkpoint"):
            r.check_segment(original,raw[:-1],computed)

    @torch.no_grad()
    def test_feedback(self):
        net = r.initialize(0)[0][0]
        rows = r.fixtures(0)[:16]
        p = [5,4,3,0,7,2,6,1]
        z = r.feedback(net,rows,p)
        self.assertEqual(z["feedback_changes"],1)
        self.assertEqual(z["answer_changes"],1)
        a = r.action_inputs(rows,False)
        out = net(*a)
        for (u,s),(v,t) in zip(out,r.analytical(net,a)):
            torch.testing.assert_close(u.double(),v,rtol=2.e-5,atol=2.e-5)
            torch.testing.assert_close(s.double(),t,rtol=2.e-5,atol=2.e-5)

    def test_projector_ties(self):
        from matchup.structure import path
        equal = (r.D==0).astype(float)
        heads = [equal]*3
        steps = path(heads)
        projected = r.sparse(steps,heads,r.signed_gram())
        # Under a transposition of teams, the teacher remains identical.
        maps = [r.mapping([j if a==i else i if a==j else a for a in range(8)]) for i,j in r.P]
        self.assertTrue(all(np.array_equal(equal,equal[p]) for p in maps))
        self.assertTrue(any(not np.array_equal(projected!=0,projected[p]!=0) for p in maps))
        steps[-1]["gain"] += .01
        with self.assertRaisesRegex(ValueError,"gain"):
            r.sparse(steps,heads,r.signed_gram())


if __name__=="__main__":
    unittest.main()
